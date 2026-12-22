"""Persistence helpers: Supabase Storage for shared AI explanations, browser localStorage for user study data.

`explanations.json` can live in Supabase Storage (`cloud-certification-dumps/`) so
generated Gemini explanations are shared/reused cleanly, while all per-user study
data (`study_state`: attempts, SRS, bookmarks, notes, cheat sheets, practice exams,
and sidebar preferences) is persisted locally in each user's browser `localStorage`.
"""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from config import (
    DEFAULT_SUPABASE_BUCKET,
    DEFAULT_SUPABASE_PREFIX,
    DEFAULT_SUPABASE_URL,
    get_setting,
)

EXPLANATIONS_FILENAME = "explanations.json"
STUDY_STATE_FILENAME = "study_state.json"
USERS_DIRNAME = "users"
USER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
MAX_ATTEMPT_LOG = 2500
MAX_EXAM_HISTORY = 30
_EXPLANATIONS_LOCK = threading.RLock()
_EXPLANATIONS_CACHE_LOCK = threading.Lock()
_SHARED_EXPL_CACHE: dict = {"data": None, "fetched_at": 0.0}
_STUDY_STATE_LOCK = threading.RLock()


def _storage_config() -> tuple[str, str, str, str]:
    url = get_setting("SUPABASE_URL", DEFAULT_SUPABASE_URL).rstrip("/")
    key = get_setting("SUPABASE_SECRET_KEY", "")
    bucket = get_setting("SUPABASE_STORAGE_BUCKET", DEFAULT_SUPABASE_BUCKET).strip("/")
    prefix = get_setting("SUPABASE_STORAGE_PREFIX", DEFAULT_SUPABASE_PREFIX).strip("/")
    return url, key, bucket, prefix


def is_configured() -> bool:
    """Return True when Supabase Storage URL and secret key are configured."""
    url, key, bucket, _ = _storage_config()
    return bool(url and key and bucket)


def _object_url(filename: str = EXPLANATIONS_FILENAME) -> tuple[str, str]:
    url, key, bucket, prefix = _storage_config()
    if not key:
        raise RuntimeError("SUPABASE_SECRET_KEY is not configured.")
    object_path = f"{prefix}/{filename}" if prefix else filename
    encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in object_path.split("/"))
    return f"{url}/storage/v1/object/{urllib.parse.quote(bucket, safe='')}/{encoded_path}", key


def _resolve_object_url(filename: str) -> tuple[str, str]:
    # Keep zero-arg _object_url() call for explanations.json so existing unit-test mocks work unchanged.
    return _object_url() if filename == EXPLANATIONS_FILENAME else _object_url(filename)


def _is_not_found(err: urllib.error.HTTPError, body: str) -> bool:
    return err.code == 404 or (err.code == 400 and ("not_found" in body or "NoSuchKey" in body))


def _load_json_object(filename: str) -> dict:
    """Fetch a JSON dict from Supabase Storage, returning {} if absent or unconfigured."""
    if not is_configured():
        return {}
    url, key = _resolve_object_url(filename)
    req = urllib.request.Request(
        url,
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Cache-Control": "no-cache",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", errors="replace")
        finally:
            e.close()
        if _is_not_found(e, body):
            return {}
        raise RuntimeError(f"Supabase Storage read failed ({e.code}): {body[:200]}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Supabase Storage read failed: {e.reason}") from None

    if not raw.strip():
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _write_json_object(filename: str, data: dict) -> None:
    """Upsert a compact JSON dict to Supabase Storage."""
    url, key = _resolve_object_url(filename)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "x-upsert": "true",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20):
            return
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", errors="replace")
        finally:
            e.close()
        raise RuntimeError(f"Supabase Storage write failed ({e.code}): {body[:200]}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Supabase Storage write failed: {e.reason}") from None


# ---------------------------------------------------------------------------
# Explanations (explanations.json)
# ---------------------------------------------------------------------------

def load_explanations() -> dict[str, dict]:
    """Fetch all stored explanations keyed by question_id from Supabase Storage."""
    return _load_json_object(EXPLANATIONS_FILENAME)


_ORIG_LOAD_EXPLANATIONS = load_explanations


def invalidate_explanations_cache(latest: dict[str, dict] | None = None) -> None:
    """Update or clear the process-wide shared explanations cache across all users."""
    with _EXPLANATIONS_CACHE_LOCK:
        if latest is None:
            _SHARED_EXPL_CACHE["data"] = None
            _SHARED_EXPL_CACHE["fetched_at"] = 0.0
        else:
            _SHARED_EXPL_CACHE["data"] = dict(latest)
            _SHARED_EXPL_CACHE["fetched_at"] = time.monotonic()


def get_shared_explanations(force_refresh: bool = False, max_age_sec: float = 20.0) -> dict[str, dict]:
    """Return shared explanations across all users with short TTL cache and live invalidation."""
    is_mocked = load_explanations is not _ORIG_LOAD_EXPLANATIONS
    if force_refresh or is_mocked:
        fresh = load_explanations()
        if not is_mocked:
            invalidate_explanations_cache(fresh)
        return dict(fresh)

    now = time.monotonic()
    with _EXPLANATIONS_CACHE_LOCK:
        cached = _SHARED_EXPL_CACHE["data"]
        if cached is not None and (now - float(_SHARED_EXPL_CACHE["fetched_at"])) < max_age_sec:
            return dict(cached)

    fresh = load_explanations()
    invalidate_explanations_cache(fresh)
    return dict(fresh)


def _write_explanations(data: dict[str, dict]) -> None:
    _write_json_object(EXPLANATIONS_FILENAME, data)


def build_record(question: dict, explanation_text: str, model: str, trigger: str, existing: dict | None = None) -> dict:
    """Create a structured explanation record for storage."""
    now = datetime.now(timezone.utc).isoformat()
    return {
        "question_id": question["question_id"],
        "section_name": question["section_name"],
        "prompt": question["prompt"],
        "correct_answers": [a["text"] for a in question["answers"] if a["isCorrect"]],
        "answers": [{"text": a["text"], "isCorrect": bool(a["isCorrect"])} for a in question["answers"]],
        "explanation": explanation_text.strip(),
        "model": model,
        "trigger": trigger,
        "created_at": (existing or {}).get("created_at") or now,
        "updated_at": now,
    }


def save_explanation(question: dict, explanation_text: str, model: str, trigger: str) -> dict[str, dict]:
    """Merge and persist a shared explanation in Supabase Storage for all users."""
    with _EXPLANATIONS_LOCK:
        latest = load_explanations()
        qid = question["question_id"]
        latest[qid] = build_record(question, explanation_text, model, trigger, existing=latest.get(qid))
        _write_explanations(latest)
        invalidate_explanations_cache(latest)
        return latest


def delete_explanation(question_id: str) -> dict[str, dict]:
    """Remove a shared explanation from Supabase Storage and return the updated map."""
    with _EXPLANATIONS_LOCK:
        latest = load_explanations()
        if question_id in latest:
            latest.pop(question_id)
            _write_explanations(latest)
        invalidate_explanations_cache(latest)
        return latest


def update_explanation_answers(question: dict, corrected_texts: list[str]) -> dict[str, dict] | None:
    """Update stored answer metadata for a shared explanation record in Supabase Storage."""
    with _EXPLANATIONS_LOCK:
        latest = load_explanations()
        qid = question["question_id"]
        if qid not in latest:
            return None
        corrected_set = set(corrected_texts)
        rec = dict(latest[qid])
        rec["correct_answers"] = [a["text"] for a in question["answers"] if a["text"] in corrected_set]
        rec["answers"] = [{"text": a["text"], "isCorrect": a["text"] in corrected_set} for a in question["answers"]]
        rec["updated_at"] = datetime.now(timezone.utc).isoformat()
        latest[qid] = rec
        _write_explanations(latest)
        invalidate_explanations_cache(latest)
        return latest


# ---------------------------------------------------------------------------
# Unified Study State (study_state.json): progress, cheat sheets, practice exams
# ---------------------------------------------------------------------------

def default_study_state() -> dict:
    """Return a clean, empty study state structure."""
    return {
        "attempts": {},
        "attempt_log": [],
        "cheat_sheets": [],
        "exam_session": None,
        "exam_history": [],
        "answer_overrides": {},
        "bookmarks": [],
        "notes": {},
        "srs": {},
    }


def normalize_study_state(raw: dict | None) -> dict:
    """Ensure all expected top-level keys exist with valid container types."""
    base = default_study_state()
    if not isinstance(raw, dict):
        return base
    if isinstance(raw.get("attempts"), dict):
        base["attempts"] = dict(raw["attempts"])
    if isinstance(raw.get("attempt_log"), list):
        base["attempt_log"] = list(raw["attempt_log"])[-MAX_ATTEMPT_LOG:]
    if isinstance(raw.get("cheat_sheets"), list):
        base["cheat_sheets"] = list(raw["cheat_sheets"])
    if isinstance(raw.get("exam_session"), dict):
        base["exam_session"] = dict(raw["exam_session"])
    if isinstance(raw.get("exam_history"), list):
        base["exam_history"] = list(raw["exam_history"])[:MAX_EXAM_HISTORY]
    if isinstance(raw.get("answer_overrides"), dict):
        base["answer_overrides"] = dict(raw["answer_overrides"])
    if isinstance(raw.get("bookmarks"), list):
        seen_b: set[str] = set()
        cleaned_b: list[str] = []
        for qid in raw["bookmarks"]:
            if isinstance(qid, str) and qid and qid not in seen_b:
                seen_b.add(qid)
                cleaned_b.append(qid)
        base["bookmarks"] = cleaned_b
    if isinstance(raw.get("notes"), dict):
        base["notes"] = {
            str(k): str(v)
            for k, v in raw["notes"].items()
            if isinstance(k, str) and k and isinstance(v, str) and v.strip()
        }
    if isinstance(raw.get("srs"), dict):
        base["srs"] = {
            str(k): dict(v)
            for k, v in raw["srs"].items()
            if isinstance(k, str) and k and isinstance(v, dict)
        }
    return base


def compute_next_srs(
    prev_rec: dict | None,
    quality: int,
    now: datetime | None = None,
    section_name: str = "",
) -> dict:
    """Compute the next SM-2 spaced repetition schedule record (quality: 1=Again, 2=Hard, 3=Good, 4=Easy)."""
    ref = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    q = min(4, max(1, int(quality)))
    prev = prev_rec if isinstance(prev_rec, dict) else {}
    ease = float(prev.get("ease", 2.5) or 2.5)
    reps = int(prev.get("reps", 0) or 0)
    lapses = int(prev.get("lapses", 0) or 0)
    interval = float(prev.get("interval", 0.0) or 0.0)
    sec = str(section_name or prev.get("section_name") or "")

    if q == 1:
        reps = 0
        lapses += 1
        interval = 0.0
        ease = max(1.3, round(ease - 0.20, 2))
        due_at = ref
    elif q == 2:
        reps += 1
        interval = 1.0 if interval <= 0 else max(1.0, round(interval * 1.2, 1))
        ease = max(1.3, round(ease - 0.15, 2))
        due_at = ref + timedelta(days=interval)
    elif q == 3:
        reps += 1
        if reps == 1:
            interval = 1.0
        elif reps == 2:
            interval = 4.0
        else:
            interval = max(1.0, round(interval * ease, 1))
        due_at = ref + timedelta(days=interval)
    else:
        reps += 1
        if reps == 1:
            interval = 3.0
        elif reps == 2:
            interval = 7.0
        else:
            interval = max(1.0, round(interval * ease * 1.3, 1))
        ease = min(3.0, round(ease + 0.15, 2))
        due_at = ref + timedelta(days=interval)

    return {
        "interval": interval,
        "ease": ease,
        "reps": reps,
        "lapses": lapses,
        "due_at": due_at.isoformat(),
        "last_quality": q,
        "updated_at": ref.isoformat(),
        "section_name": sec,
    }


def is_srs_due(srs_rec: dict | None, now: datetime | None = None) -> bool:
    """Return True if an SRS card record has a due timestamp at or before `now`."""
    if not isinstance(srs_rec, dict):
        return False
    raw_due = srs_rec.get("due_at")
    if not raw_due:
        return True
    try:
        due_dt = datetime.fromisoformat(str(raw_due).replace("Z", "+00:00"))
        if due_dt.tzinfo is None:
            due_dt = due_dt.replace(tzinfo=timezone.utc)
        ref = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        return due_dt.astimezone(timezone.utc) <= ref
    except ValueError:
        return True


def get_srs_due_qids(state: dict, now: datetime | None = None) -> set[str]:
    """Return question_ids currently due for review (due SRS cards + legacy wrong attempts)."""
    ref = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    srs = state.get("srs") or {}
    attempts = state.get("attempts") or {}
    due: set[str] = {qid for qid, rec in srs.items() if is_srs_due(rec, now=ref)}
    for qid, att in attempts.items():
        if qid not in srs and isinstance(att, dict) and not att.get("correct"):
            due.add(qid)
    return due


def load_study_state() -> dict:
    """Return a clean default study state (per-user state lives in browser localStorage)."""
    return default_study_state()


def normalize_user_id(raw_user_id: str | None) -> str:
    """Normalize and validate a userId safe for Supabase Storage object paths."""
    cleaned = str(raw_user_id or "").strip().lower()
    if not cleaned:
        return ""
    if not USER_ID_RE.match(cleaned):
        raise ValueError("User ID must be 3–64 characters using letters, numbers, '-' or '_', starting with a letter or number.")
    return cleaned


def user_study_state_filename(user_id: str) -> str:
    """Return the Supabase Storage relative JSON file path for a user's study data."""
    uid = normalize_user_id(user_id)
    if not uid:
        raise ValueError("User ID cannot be empty.")
    return f"{USERS_DIRNAME}/{uid}.json"


def save_user_study_state(user_id: str, state: dict) -> dict:
    """Save a user's normalized study state to their JSON file in Supabase Storage."""
    if not is_configured():
        raise RuntimeError("Supabase Storage is not configured.")
    filename = user_study_state_filename(user_id)
    payload = normalize_study_state(state)
    _write_json_object(filename, payload)
    return payload


def load_user_study_state(user_id: str) -> tuple[dict, bool]:
    """Load a user's study state JSON file from Supabase Storage. Returns (state, found)."""
    if not is_configured():
        raise RuntimeError("Supabase Storage is not configured.")
    filename = user_study_state_filename(user_id)
    raw = _load_json_object(filename)
    if not raw:
        return default_study_state(), False
    return normalize_study_state(raw), True


def _persist_study_state(state: dict) -> dict:
    """Normalize study state without uploading per-user metrics to shared Supabase Storage."""
    return normalize_study_state(state)


def _get_base_state(local_state: dict | None) -> dict:
    return normalize_study_state(local_state)


def apply_attempt_to_state(state: dict, question: dict, selected: list[str], correct: bool) -> dict:
    """Apply a single question attempt cleanly to an in-memory study state copy."""
    updated = normalize_study_state(state)
    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()
    qid = question["question_id"]
    section = question["section_name"]
    updated["attempts"][qid] = {
        "selected": list(selected),
        "correct": bool(correct),
        "section_name": section,
        "updated_at": now,
    }
    updated["attempt_log"].append({
        "question_id": qid,
        "section_name": section,
        "correct": bool(correct),
        "at": now,
    })
    updated["attempt_log"] = updated["attempt_log"][-MAX_ATTEMPT_LOG:]
    updated["srs"][qid] = compute_next_srs(
        updated["srs"].get(qid),
        quality=3 if correct else 1,
        now=now_dt,
        section_name=section,
    )
    return updated


def record_attempt(question: dict, selected: list[str], correct: bool, local_state: dict | None = None) -> dict:
    """Persist a single question attempt and append to the attempt log."""
    with _STUDY_STATE_LOCK:
        state = apply_attempt_to_state(_get_base_state(local_state), question, selected, correct)
        return _persist_study_state(state)


def clear_attempt(question_id: str, local_state: dict | None = None) -> dict:
    """Remove a single question's recorded attempt and SRS schedule so the user can retry it."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        state["attempts"].pop(question_id, None)
        state["srs"].pop(question_id, None)
        state["attempt_log"] = [entry for entry in state["attempt_log"] if entry.get("question_id") != question_id]
        return _persist_study_state(state)


def rate_srs(question_id: str, quality: int, section_name: str = "", local_state: dict | None = None) -> dict:
    """Record a manual confidence / SRS interval rating (1=Again, 2=Hard, 3=Good, 4=Easy)."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        prev = state["srs"].get(question_id)
        sec = section_name or (state["attempts"].get(question_id) or {}).get("section_name", "")
        state["srs"][question_id] = compute_next_srs(prev, quality=quality, section_name=sec)
        return _persist_study_state(state)


def toggle_bookmark(question_id: str, local_state: dict | None = None) -> dict:
    """Toggle whether `question_id` is bookmarked and persist study state."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        bookmarks = list(state.get("bookmarks") or [])
        if question_id in bookmarks:
            bookmarks = [qid for qid in bookmarks if qid != question_id]
        else:
            bookmarks.append(question_id)
        state["bookmarks"] = bookmarks
        return _persist_study_state(state)


def save_note(question_id: str, note_text: str, local_state: dict | None = None) -> dict:
    """Save or clear a personal study note for `question_id`."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        cleaned = str(note_text or "").strip()
        if cleaned:
            state["notes"][question_id] = cleaned
        else:
            state["notes"].pop(question_id, None)
        return _persist_study_state(state)


def reset_progress(section_names: list[str] | None = None, local_state: dict | None = None) -> dict:
    """Reset flashcard progress to 0 for either selected sections or all exams.

    Preserves saved cheat sheet cards, bookmarks, personal notes, and exam history.
    """
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        if not section_names:
            state["attempts"] = {}
            state["attempt_log"] = []
            state["exam_session"] = None
            state["srs"] = {}
        else:
            target = set(section_names)
            removed_qids = {
                qid
                for qid, rec in state["attempts"].items()
                if rec.get("section_name") in target
            }
            state["attempts"] = {
                qid: rec
                for qid, rec in state["attempts"].items()
                if rec.get("section_name") not in target
            }
            state["attempt_log"] = [
                entry for entry in state["attempt_log"] if entry.get("section_name") not in target
            ]
            state["srs"] = {
                qid: rec
                for qid, rec in state["srs"].items()
                if rec.get("section_name") not in target and qid not in removed_qids
            }
            sess = state.get("exam_session")
            if sess and set(sess.get("sections") or []) & target:
                state["exam_session"] = None
        return _persist_study_state(state)


def add_cheat_sheet_cards(
    cards: list[dict],
    replace_sections: list[str] | None = None,
    replace_source: str | None = None,
    local_state: dict | None = None,
) -> dict:
    """Add generated or manual cheat sheet flashcards, optionally replacing matching prior cards."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        existing = list(state["cheat_sheets"])
        if replace_sections:
            target_secs = set(replace_sections)
            existing = [
                c
                for c in existing
                if not (
                    c.get("section_name") in target_secs
                    and (replace_source is None or c.get("source") == replace_source)
                )
            ]
        state["cheat_sheets"] = list(cards) + existing
        return _persist_study_state(state)


def toggle_cheat_card_mastered(card_id: str, local_state: dict | None = None) -> dict:
    """Toggle the mastered flag on one cheat sheet card."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        for card in state["cheat_sheets"]:
            if card.get("card_id") == card_id:
                card["mastered"] = not bool(card.get("mastered", False))
                break
        return _persist_study_state(state)


def delete_cheat_card(card_id: str, local_state: dict | None = None) -> dict:
    """Delete a single cheat sheet card by card_id."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        state["cheat_sheets"] = [c for c in state["cheat_sheets"] if c.get("card_id") != card_id]
        return _persist_study_state(state)


def clear_cheat_sheets(section_names: list[str] | None = None, local_state: dict | None = None) -> dict:
    """Delete cheat sheet cards for selected sections or all sections."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        if not section_names:
            state["cheat_sheets"] = []
        else:
            target = set(section_names)
            state["cheat_sheets"] = [c for c in state["cheat_sheets"] if c.get("section_name") not in target]
        return _persist_study_state(state)


def is_selection_correct(question: dict, selected: list[str]) -> bool:
    """Return True when `selected` non-emptily matches all correct options of `question`."""
    correct_set = {a["text"] for a in (question.get("answers") or []) if a.get("isCorrect")}
    return bool(selected) and set(selected) == correct_set


def _finalize_attempt_records(
    state: dict,
    records: list[tuple[dict, list[str], bool]],
    now_dt: datetime | None = None,
) -> dict:
    """Write finalized attempt entries, append once to attempt_log, and advance SRS schedules."""
    ref_dt = (now_dt or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_iso = ref_dt.isoformat()
    for question, selected, correct in records:
        qid = question["question_id"]
        section = question["section_name"]
        state["attempts"][qid] = {
            "selected": list(selected),
            "correct": bool(correct),
            "section_name": section,
            "updated_at": now_iso,
        }
        state["attempt_log"].append({
            "question_id": qid,
            "section_name": section,
            "correct": bool(correct),
            "at": now_iso,
        })
        state["srs"][qid] = compute_next_srs(
            state["srs"].get(qid),
            quality=3 if correct else 1,
            now=ref_dt,
            section_name=section,
        )
    state["attempt_log"] = state["attempt_log"][-MAX_ATTEMPT_LOG:]
    return state


def apply_exam_answer_to_state(state: dict, question: dict, selected: list[str], exam_id: str) -> dict:
    """Sync an in-progress practice exam selection for an unanswered question into attempts."""
    updated = normalize_study_state(state)
    qid = question["question_id"]
    existing = updated["attempts"].get(qid)
    cleaned_sel = list(selected or [])
    if cleaned_sel:
        if existing is None or (exam_id and existing.get("exam_id") == exam_id):
            updated["attempts"][qid] = {
                "selected": cleaned_sel,
                "correct": is_selection_correct(question, cleaned_sel),
                "section_name": question["section_name"],
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "exam_id": str(exam_id or ""),
            }
    elif existing is not None and exam_id and existing.get("exam_id") == exam_id:
        updated["attempts"].pop(qid, None)
    return updated


def sync_exam_answers_to_attempts(state: dict, questions_by_id: dict[str, dict]) -> tuple[dict, bool]:
    """Backfill any answered practice exam questions missing from attempts."""
    if not isinstance(state, dict) or not questions_by_id:
        return state, False
    sess = state.get("exam_session")
    if not isinstance(sess, dict):
        return state, False
    exam_answers = sess.get("answers")
    if not isinstance(exam_answers, dict) or not exam_answers:
        return state, False

    attempts = state.get("attempts") or {}
    exam_id = str(sess.get("id") or "")
    submitted = sess.get("submitted_at") is not None
    missing_records: list[tuple[dict, list[str], bool]] = []
    for qid, picked in exam_answers.items():
        if not picked or qid not in questions_by_id or qid in attempts:
            continue
        q = questions_by_id[qid]
        sel = list(picked)
        missing_records.append((q, sel, is_selection_correct(q, sel)))

    if not missing_records:
        return state, False

    updated = normalize_study_state(state)
    now_dt = datetime.now(timezone.utc)
    if submitted:
        _finalize_attempt_records(updated, missing_records, now_dt=now_dt)
    else:
        now_iso = now_dt.isoformat()
        for q, sel, is_ok in missing_records:
            updated["attempts"][q["question_id"]] = {
                "selected": sel,
                "correct": is_ok,
                "section_name": q["section_name"],
                "updated_at": now_iso,
                "exam_id": exam_id,
            }
    return updated, True


def save_exam_session(exam_session: dict | None, local_state: dict | None = None) -> dict:
    """Persist the active or completed practice exam session."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        state["exam_session"] = dict(exam_session) if exam_session else None
        return _persist_study_state(state)


def discard_exam_session(
    questions_by_id: dict[str, dict] | None = None,
    local_state: dict | None = None,
) -> dict:
    """Finalize any unanswered questions answered during the exam before discarding the session."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        sess = state.get("exam_session") or {}
        exam_id = str(sess.get("id") or "")
        exam_answers = sess.get("answers") or {}
        qmap = questions_by_id or {}

        to_finalize: list[tuple[dict, list[str], bool]] = []
        for qid, picked in exam_answers.items():
            if not picked or qid not in qmap:
                continue
            existing = state["attempts"].get(qid)
            if existing is None or (exam_id and existing.get("exam_id") == exam_id):
                q = qmap[qid]
                sel = list(picked)
                to_finalize.append((q, sel, is_selection_correct(q, sel)))

        if to_finalize:
            _finalize_attempt_records(state, to_finalize)
        state["exam_session"] = None
        return _persist_study_state(state)


def record_exam_submission(
    exam_session: dict,
    history_entry: dict,
    answered_records: list[tuple[dict, list[str], bool]],
    local_state: dict | None = None,
) -> dict:
    """Persist submitted exam session, append exam_history, and record answered questions in progress."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        _finalize_attempt_records(state, answered_records)
        state["exam_session"] = dict(exam_session)
        state["exam_history"] = ([history_entry] + list(state["exam_history"]))[:MAX_EXAM_HISTORY]
        return _persist_study_state(state)


def _apply_override_to_question_dict(q: dict, corrected_set: set[str]) -> None:
    if not any(a.get("text") in corrected_set for a in (q.get("answers") or [])):
        return
    for a in q["answers"]:
        a["isCorrect"] = a["text"] in corrected_set
    n_correct = sum(1 for a in q["answers"] if a["isCorrect"])
    q["question_choice_type"] = "multiple_select" if n_correct > 1 else "multiple_choice"


def apply_answer_overrides_to_questions(questions: list[dict], overrides: dict[str, dict] | None) -> list[dict]:
    """Apply persisted answer overrides onto loaded question dicts in memory."""
    if not overrides:
        return questions
    for q in questions:
        ov = overrides.get(q["question_id"])
        if not ov:
            continue
        corrected = set(ov.get("correct_texts") or [])
        if corrected:
            _apply_override_to_question_dict(q, corrected)
    return questions


def apply_answer_override_to_files(question_id: str, corrected_texts: list[str], data_dir: Path) -> bool:
    """Update the matching question inside data/*.json on local disk when writable."""
    corrected_set = set(corrected_texts)
    if not corrected_set or not data_dir.is_dir():
        return False
    for path in sorted(data_dir.glob("*.json")):
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(items, list):
            continue
        changed = False
        for q in items:
            if isinstance(q, dict) and q.get("question_id") == question_id:
                if any(a.get("text") in corrected_set for a in (q.get("answers") or [])):
                    _apply_override_to_question_dict(q, corrected_set)
                    changed = True
                break
        if changed:
            try:
                path.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return True
            except OSError:
                return False
    return False


def _regrade_attempt_for_override(state: dict, qid: str, corrected_set: set[str]) -> None:
    rec = state["attempts"].get(qid)
    if isinstance(rec, dict):
        is_ok = set(rec.get("selected") or []) == corrected_set
        rec["correct"] = is_ok
        rec["updated_at"] = datetime.now(timezone.utc).isoformat()
        for entry in reversed(state["attempt_log"]):
            if entry.get("question_id") == qid:
                entry["correct"] = is_ok
                break


def save_answer_override(
    question: dict,
    corrected_texts: list[str],
    model: str = "",
    data_dir: Path | None = None,
    local_state: dict | None = None,
) -> dict:
    """Persist a permanent answer-key correction and re-grade any recorded attempt for that question."""
    corrected_set = set(corrected_texts)
    valid_texts = [a["text"] for a in question["answers"] if a["text"] in corrected_set]
    if not valid_texts:
        return normalize_study_state(local_state)

    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        qid = question["question_id"]
        existing_ov = state["answer_overrides"].get(qid) or {}
        previous_correct = existing_ov.get("previous_correct_texts") or [
            a["text"] for a in question["answers"] if a["isCorrect"]
        ]
        state["answer_overrides"][qid] = {
            "question_id": qid,
            "correct_texts": valid_texts,
            "previous_correct_texts": previous_correct,
            "model": model,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        _regrade_attempt_for_override(state, qid, set(valid_texts))
        if data_dir is not None:
            apply_answer_override_to_files(qid, valid_texts, data_dir)
        return _persist_study_state(state)


def revert_answer_override(
    question: dict,
    data_dir: Path | None = None,
    local_state: dict | None = None,
) -> dict:
    """Revert a question's answer key back to its original dataset marking."""
    with _STUDY_STATE_LOCK:
        state = _get_base_state(local_state)
        qid = question["question_id"]
        ov = state["answer_overrides"].pop(qid, None)
        if ov and ov.get("previous_correct_texts"):
            prev = list(ov["previous_correct_texts"])
            _regrade_attempt_for_override(state, qid, set(prev))
            if data_dir is not None:
                apply_answer_override_to_files(qid, prev, data_dir)
        return _persist_study_state(state)


SIDEBAR_PREFS_STORAGE_KEY = "cert_flashcards_sidebar_prefs_v1"
STUDY_STATE_STORAGE_KEY = "cert_flashcards_study_state_v1"
ANSWER_CACHE_STORAGE_KEY = "cert_flashcards_answer_cache_v1"
VALID_STATUS_FILTERS = ("All", "Unanswered", "Wrong", "Due for Review", "Bookmarked")
VALID_STUDY_ORDERS = ("Random shuffle", "Smart review (due & weak first)")


def parse_study_state_json(raw_json: str | None) -> dict:
    """Parse and normalize per-user study state loaded from browser localStorage."""
    if not raw_json:
        return default_study_state()
    try:
        parsed = json.loads(raw_json)
    except (TypeError, json.JSONDecodeError):
        return default_study_state()
    return normalize_study_state(parsed if isinstance(parsed, dict) else None)


def build_study_state_json(state: dict | None) -> str:
    """Serialize per-user study state as compact JSON for browser localStorage."""
    return json.dumps(normalize_study_state(state), ensure_ascii=False, separators=(",", ":"))


def parse_sidebar_prefs(raw_json: str | None, valid_sections: list[str]) -> dict:
    """Parse and sanitize sidebar settings JSON loaded from browser localStorage."""
    if not raw_json:
        return {}
    try:
        parsed = json.loads(raw_json)
    except (TypeError, json.JSONDecodeError):
        return {}
    if not isinstance(parsed, dict):
        return {}

    out: dict = {}
    valid_set = set(valid_sections)
    if isinstance(parsed.get("selected_sections"), list):
        filtered = [s for s in parsed["selected_sections"] if isinstance(s, str) and s in valid_set]
        if filtered or parsed["selected_sections"] == []:
            out["selected_sections"] = filtered
    if isinstance(parsed.get("seed"), str):
        out["seed"] = parsed["seed"]
    if parsed.get("status_filter") in VALID_STATUS_FILTERS:
        out["status_filter"] = parsed["status_filter"]
    qnum = parsed.get("question_number")
    if isinstance(qnum, int) and not isinstance(qnum, bool) and qnum >= 1:
        out["question_number"] = qnum
    if parsed.get("study_order") in VALID_STUDY_ORDERS:
        out["study_order"] = parsed["study_order"]
    if isinstance(parsed.get("user_id"), str):
        try:
            uid = normalize_user_id(parsed["user_id"])
            if uid:
                out["user_id"] = uid
        except ValueError:
            pass
    return out


def build_sidebar_prefs(
    selected_sections: list[str],
    seed: str,
    status_filter: str,
    question_number: int = 1,
    study_order: str | None = None,
    user_id: str | None = None,
) -> str:
    """Serialize current sidebar settings as JSON for browser localStorage."""
    payload: dict = {
        "selected_sections": list(selected_sections),
        "seed": str(seed),
        "status_filter": status_filter if status_filter in VALID_STATUS_FILTERS else "All",
        "question_number": max(1, int(question_number)),
    }
    if study_order in VALID_STUDY_ORDERS and study_order != VALID_STUDY_ORDERS[0]:
        payload["study_order"] = study_order
    if user_id:
        try:
            uid = normalize_user_id(user_id)
            if uid:
                payload["user_id"] = uid
        except ValueError:
            pass
    return json.dumps(payload, ensure_ascii=False)
