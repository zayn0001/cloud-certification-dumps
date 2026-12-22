from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import random
import re
import threading
import time
import uuid

import streamlit as st

import analytics
import explainer
import practice_exam
import storage

st.set_page_config(page_title="Cert Flashcards", page_icon="🧠", layout="centered")

DATA_DIR = Path(__file__).parent / "data"


@st.cache_data
def load_questions():
    """Load every question from data/*.json."""
    questions = []
    for path in sorted(DATA_DIR.glob("*.json")):
        try:
            questions.extend(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as e:
            st.sidebar.error(f"Error loading {path.name}: {e}")
    return questions


def _bump_version(counter_key: str) -> None:
    st.session_state[counter_key] = int(st.session_state.get(counter_key, 0)) + 1


def _get_cached_analytics(
    questions: list[dict],
    study_state: dict,
    explanations: dict[str, dict],
    target_sections: list[str],
) -> dict:
    """Memoize expensive analytics calculations across unchanged reruns."""
    cache = st.session_state.setdefault("_analytics_cache", {})
    key = (
        tuple(target_sections),
        int(st.session_state.get("_study_ver", 0)),
        int(st.session_state.get("_expl_ver", 0)),
        len(study_state.get("attempts") or {}),
        len(study_state.get("attempt_log") or []),
        len(study_state.get("cheat_sheets") or []),
        len(study_state.get("exam_history") or []),
        len((study_state.get("exam_session") or {}).get("answers") or {}),
        len(study_state.get("bookmarks") or []),
        len(study_state.get("notes") or {}),
        len(study_state.get("srs") or {}),
        len(explanations),
    )
    hit = cache.get(key)
    if hit is not None:
        return hit
    result = analytics.compute_exam_analytics(questions, study_state, explanations, target_sections)
    if len(cache) > 12:
        cache.clear()
    cache[key] = result
    return result


def md(text):
    """Render plain question text as Markdown: keep line breaks, don't treat `$` as LaTeX."""
    return text.replace("$", "\\$").replace("\n", "  \n")


def safe_markdown(text):
    """Escape `$` outside code spans/blocks so currency values don't render as LaTeX."""
    parts = re.split(r"(```[\s\S]*?```|`[^`\n]+`)", text)
    for idx in range(0, len(parts), 2):
        parts[idx] = parts[idx].replace("$", "\\$")
    return "".join(parts)


def render_question_prompt(prompt: str) -> None:
    """Render a question prompt, folding embedded Case Study blocks into an expander."""
    if prompt.startswith("Case Study:") and "\n\n---\n\n" in prompt:
        case_block, question_text = prompt.split("\n\n---\n\n", 1)
        lines = case_block.splitlines()
        title = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        with st.expander(f"📋 {title}", expanded=False):
            st.markdown(safe_markdown(body))
        st.markdown(safe_markdown(question_text.strip()))
    else:
        st.markdown(safe_markdown(prompt) if "```" in prompt else md(prompt))


def get_explanations(force_refresh: bool = False) -> dict[str, dict]:
    """Return shared Supabase Storage explanations across all users (auto-refreshed via short TTL cache)."""
    try:
        latest = storage.get_shared_explanations(force_refresh=force_refresh)
        prev = st.session_state.get("explanations")
        if prev is None or len(latest) != len(prev) or latest != prev:
            st.session_state.explanations = latest
            _bump_version("_expl_ver")
        st.session_state.pop("storage_error", None)
    except Exception as e:
        st.session_state.setdefault("explanations", {})
        st.session_state.storage_error = str(e)
    return st.session_state.explanations


def get_study_state(force_refresh: bool = False) -> dict:
    """Return cached per-user study state (hydrated from browser localStorage)."""
    if force_refresh or "study_state" not in st.session_state:
        st.session_state.study_state = storage.default_study_state()
        if force_refresh:
            st.session_state.pop("study_state_hydrated", None)
            st.session_state.pop("study_state_dirty", None)
            st.session_state.pop("_study_state_json_cache", None)
        _bump_version("_study_ver")
    return st.session_state.study_state


def _mutate_study_state(fn, *args, **kwargs) -> dict:
    """Apply a per-user study-state mutation cleanly in memory (synced to browser localStorage)."""
    _flush_background_saves()
    current = get_study_state()
    updated = fn(*args, local_state=current, **kwargs)
    st.session_state.study_state = updated
    st.session_state["study_state_dirty"] = True
    st.session_state["study_state_hydrated"] = True
    st.session_state.pop("_study_state_json_cache", None)
    _bump_version("_study_ver")
    return updated


class _temporarily_unconfigured:
    """Context manager to execute a storage helper purely in memory when remote save fails."""

    def __enter__(self):
        self._orig = storage.is_configured
        storage.is_configured = lambda: False

    def __exit__(self, exc_type, exc, tb):
        storage.is_configured = self._orig


def _apply_permanent_answer_correction(question: dict, corrected_texts: list[str], model_used: str = "") -> None:
    """Persist a user answer-key override to browser-local study_state and update shared explanations if present."""
    qid = question["question_id"]
    updated_state = _mutate_study_state(
        storage.save_answer_override,
        question,
        corrected_texts,
        model=model_used,
        data_dir=None,
    )
    overrides = updated_state.get("answer_overrides") or {}
    storage.apply_answer_overrides_to_questions([question, *(st.session_state.get("order") or [])], overrides)
    shuffled_key = f"shuffled-{qid}"
    if shuffled_key in st.session_state:
        corrected_set = set(corrected_texts)
        for ans in st.session_state[shuffled_key]:
            ans["isCorrect"] = ans["text"] in corrected_set

    load_questions.clear()
    st.session_state.setdefault("corrected_notices", {})[qid] = list(corrected_texts)

    if storage.is_configured():
        try:
            updated_expl = storage.update_explanation_answers(question, corrected_texts)
            if updated_expl is not None:
                st.session_state.explanations = updated_expl
                _bump_version("_expl_ver")
        except Exception as e:
            st.session_state.storage_error = str(e)
    elif qid in st.session_state.get("explanations", {}):
        corrected_set = set(corrected_texts)
        expl_map = dict(st.session_state.explanations)
        rec = dict(expl_map[qid])
        rec["correct_answers"] = [a["text"] for a in question["answers"] if a["text"] in corrected_set]
        rec["answers"] = [{"text": a["text"], "isCorrect": a["text"] in corrected_set} for a in question["answers"]]
        expl_map[qid] = rec
        st.session_state.explanations = expl_map
        _bump_version("_expl_ver")


def _resolve_answer_correction(
    question: dict,
    raw_text: str,
    model_used: str = "",
    has_override: bool = False,
) -> tuple[str, list[str] | None]:
    """Extract or resolve corrected answers without mutating Streamlit state (safe for worker threads)."""
    clean_text, corrected_texts = explainer.extract_corrected_answers(question, raw_text)
    if corrected_texts is None and not has_override and explainer.explanation_contradicts_answer(clean_text):
        if explainer.is_configured():
            try:
                corrected_texts = explainer.resolve_corrected_answers(question, clean_text, model=model_used or None)
            except Exception:
                corrected_texts = None
    return clean_text, corrected_texts


def _maybe_correct_answer_from_explanation(question: dict, raw_text: str, model_used: str = "") -> str:
    """Detect if an explanation states a different correct answer; apply permanently and return clean text."""
    qid = question["question_id"]
    overrides = get_study_state().get("answer_overrides") or {}
    clean_text, corrected_texts = _resolve_answer_correction(
        question,
        raw_text,
        model_used=model_used,
        has_override=(qid in overrides),
    )
    if corrected_texts:
        _apply_permanent_answer_correction(question, corrected_texts, model_used=model_used)
    return clean_text


def _execute_explanation_generation(
    question_snapshot: dict,
    trigger: str,
    force_regenerate: bool,
    storage_configured: bool,
    has_override: bool,
) -> dict:
    """Run Gemini explanation generation and Supabase persistence without touching Streamlit state."""
    qid = question_snapshot["question_id"]
    if not force_regenerate and storage_configured:
        try:
            latest = storage.load_explanations()
            if qid in latest:
                raw_existing = latest[qid].get("explanation", "")
                model_existing = latest[qid].get("model", "")
                clean_existing, corrected_existing = _resolve_answer_correction(
                    question_snapshot,
                    raw_existing,
                    model_used=model_existing,
                    has_override=has_override,
                )
                return {
                    "question_id": qid,
                    "trigger": trigger,
                    "model_used": model_existing,
                    "explanation_text": clean_existing,
                    "corrected_texts": corrected_existing,
                    "latest_explanations": latest,
                    "record": None,
                    "storage_error": None,
                    "error": None,
                }
        except Exception as e:
            storage_err_on_load = str(e)
        else:
            storage_err_on_load = None
    else:
        storage_err_on_load = None

    try:
        raw_text, model_used = explainer.generate_explanation(question_snapshot)
    except Exception as e:
        return {
            "question_id": qid,
            "trigger": trigger,
            "model_used": "",
            "explanation_text": "",
            "corrected_texts": None,
            "latest_explanations": None,
            "record": None,
            "storage_error": storage_err_on_load,
            "error": str(e),
        }

    clean_text, corrected_texts = _resolve_answer_correction(
        question_snapshot,
        raw_text,
        model_used=model_used,
        has_override=has_override,
    )

    if storage_configured:
        try:
            latest = storage.save_explanation(question_snapshot, clean_text, model_used, trigger)
            return {
                "question_id": qid,
                "trigger": trigger,
                "model_used": model_used,
                "explanation_text": clean_text,
                "corrected_texts": corrected_texts,
                "latest_explanations": latest,
                "record": None,
                "storage_error": None,
                "error": None,
            }
        except Exception as e:
            storage_err_on_save = str(e)
    else:
        storage_err_on_save = storage_err_on_load

    record = storage.build_record(question_snapshot, clean_text, model_used, trigger)
    return {
        "question_id": qid,
        "trigger": trigger,
        "model_used": model_used,
        "explanation_text": clean_text,
        "corrected_texts": corrected_texts,
        "latest_explanations": None,
        "record": record,
        "storage_error": storage_err_on_save,
        "error": None,
    }


def _apply_explanation_job_result(res: dict, target_question: dict) -> bool:
    """Commit a completed explanation job result into Streamlit session state."""
    qid = res["question_id"]
    ai_errors = st.session_state.setdefault("ai_errors", {})
    if res.get("error"):
        ai_errors[qid] = res["error"]
        if res.get("storage_error"):
            st.session_state.storage_error = res["storage_error"]
        return False

    ai_errors.pop(qid, None)
    if res.get("latest_explanations") is not None:
        st.session_state.explanations = res["latest_explanations"]
        _bump_version("_expl_ver")
    elif res.get("record") is not None:
        explanations = dict(st.session_state.get("explanations", {}))
        existing = explanations.get(qid)
        rec = dict(res["record"])
        if existing and existing.get("created_at"):
            rec["created_at"] = existing["created_at"]
        explanations[qid] = rec
        st.session_state.explanations = explanations
        _bump_version("_expl_ver")

    if res.get("storage_error"):
        st.session_state.storage_error = res["storage_error"]
    else:
        st.session_state.pop("storage_error", None)

    if res.get("corrected_texts"):
        _apply_permanent_answer_correction(
            target_question,
            res["corrected_texts"],
            model_used=res.get("model_used", ""),
        )
    return True


def _commit_completed_background_jobs(questions_list: list[dict] | None = None) -> bool:
    """Harvest completed background explanation, attempt, and cloud-sync threads into session state."""
    changed = False
    cloud_state = st.session_state.get("bg_cloud_sync_state")
    if cloud_state is not None:
        with cloud_state["lock"]:
            cloud_err = cloud_state.get("error")
            if cloud_err:
                cloud_state["error"] = None
            saved_notice = cloud_state.get("last_saved_notice")
            if saved_notice:
                cloud_state["last_saved_notice"] = None
        if cloud_err:
            st.session_state.storage_error = cloud_err
            changed = True
        if saved_notice:
            st.session_state["cloud_last_saved"] = saved_notice

    attempt_jobs = st.session_state.get("bg_attempt_jobs")
    if attempt_jobs:
        done_attempt_qids = [aqid for aqid, ajob in list(attempt_jobs.items()) if ajob.get("done")]
        for aqid in done_attempt_qids:
            ajob = attempt_jobs.pop(aqid)
            if ajob.get("error"):
                st.session_state.storage_error = ajob["error"]
                changed = True

    jobs = st.session_state.get("bg_explanation_jobs")
    if not jobs:
        return changed
    completed_qids = [qid for qid, job in list(jobs.items()) if job.get("done")]
    if not completed_qids:
        return changed
    q_by_id = {item["question_id"]: item for item in (questions_list or [])}
    for qid in completed_qids:
        job = jobs.pop(qid)
        res = job.get("result")
        if res is not None:
            target_q = q_by_id.get(qid) or job["question"]
            _apply_explanation_job_result(res, target_q)
            changed = True
    return changed


def _flush_background_attempt_jobs(qid: str | None = None) -> None:
    """Wait briefly for any in-flight background attempt save(s) before clearing or resetting."""
    jobs = st.session_state.get("bg_attempt_jobs")
    if not jobs:
        return
    targets = [qid] if qid is not None else list(jobs.keys())
    for target_qid in targets:
        job = jobs.get(target_qid)
        if job is not None and not job.get("done") and job.get("thread") is not None:
            job["thread"].join(timeout=5)
    _commit_completed_background_jobs(None)


def _flush_background_saves(qid: str | None = None) -> None:
    """Ensure pending background attempt and practice-exam saves finish before synchronous mutations."""
    _flush_background_attempt_jobs(qid)
    exam_job = st.session_state.get("bg_exam_save_state")
    if exam_job is not None:
        thread = exam_job.get("thread")
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        if exam_job.get("error"):
            st.session_state.storage_error = exam_job["error"]
            exam_job["error"] = None


def start_background_exam_save(
    exam_session: dict | None,
    question: dict | None = None,
    selected: list[str] | None = None,
) -> None:
    """Update per-user exam_session immediately in memory (synced to browser localStorage)."""
    current = get_study_state()
    updated = storage.normalize_study_state(current)
    updated["exam_session"] = copy.deepcopy(exam_session) if exam_session else None
    if question is not None and exam_session is not None:
        updated = storage.apply_exam_answer_to_state(
            updated,
            question,
            list(selected or []),
            str(exam_session.get("id") or ""),
        )
        st.session_state.pop("state_key", None)
    st.session_state.study_state = updated
    st.session_state["study_state_dirty"] = True
    st.session_state["study_state_hydrated"] = True
    st.session_state.pop("_study_state_json_cache", None)
    _bump_version("_study_ver")


def start_background_attempt(question: dict, selected: list[str], correct: bool) -> None:
    """Update per-user study_state immediately in memory (synced to browser localStorage)."""
    current = get_study_state()
    st.session_state.study_state = storage.apply_attempt_to_state(current, question, selected, correct)
    st.session_state["study_state_dirty"] = True
    st.session_state["study_state_hydrated"] = True
    st.session_state.pop("_study_state_json_cache", None)
    _bump_version("_study_ver")


def _submit_flashcard_check(question: dict, selected: list[str]) -> None:
    """Record a flashcard attempt immediately in memory + background storage, and queue wrong-answer explanation."""
    qid = question["question_id"]
    correct_texts = {a["text"] for a in question["answers"] if a["isCorrect"]}
    ok = set(selected) == correct_texts
    start_background_attempt(question, selected, ok)
    if not ok:
        existing_expls = get_explanations()
        if qid in existing_expls:
            _maybe_correct_answer_from_explanation(
                question,
                existing_expls[qid].get("explanation", ""),
                existing_expls[qid].get("model", ""),
            )
        else:
            start_background_explanation(question, trigger="wrong_answer")


def start_background_explanation(question: dict, trigger: str = "wrong_answer", force_regenerate: bool = False) -> None:
    """Launch non-blocking background generation for an explanation without delaying the answer reveal."""
    qid = question["question_id"]
    jobs = st.session_state.setdefault("bg_explanation_jobs", {})
    existing_job = jobs.get(qid)
    if existing_job is not None and not existing_job.get("done"):
        return

    st.session_state.setdefault("ai_errors", {}).pop(qid, None)
    storage_configured = storage.is_configured()
    has_override = qid in (get_study_state().get("answer_overrides") or {})
    q_snapshot = copy.deepcopy(question)
    job: dict = {
        "done": False,
        "result": None,
        "thread": None,
        "question": q_snapshot,
        "trigger": trigger,
    }

    def _worker() -> None:
        try:
            job["result"] = _execute_explanation_generation(
                q_snapshot,
                trigger,
                force_regenerate,
                storage_configured,
                has_override,
            )
        except Exception as e:
            job["result"] = {
                "question_id": qid,
                "trigger": trigger,
                "error": str(e),
            }
        finally:
            job["done"] = True

    thread = threading.Thread(target=_worker, daemon=True, name=f"bg-explain-{qid}")
    job["thread"] = thread
    jobs[qid] = job
    thread.start()


@st.fragment(run_every=0.8)
def _render_pending_explanation_fragment(question: dict) -> None:
    """Poll lightly for an in-flight background explanation and refresh once ready."""
    qid = question["question_id"]
    if _commit_completed_background_jobs([question]):
        st.rerun()
    job = st.session_state.get("bg_explanation_jobs", {}).get(qid)
    if job is None or job.get("done"):
        st.rerun()
    st.info("Generating detailed explanation in the background...", icon="⏳")


def create_and_store_explanation(question: dict, trigger: str, force_regenerate: bool = False) -> bool:
    """Generate a Gemini explanation if missing (or regenerating) and persist to Supabase Storage."""
    qid = question["question_id"]
    st.session_state.setdefault("ai_errors", {}).pop(qid, None)

    explanations = get_explanations()
    if not force_regenerate and qid in explanations:
        _maybe_correct_answer_from_explanation(
            question,
            explanations[qid].get("explanation", ""),
            explanations[qid].get("model", ""),
        )
        return True

    storage_configured = storage.is_configured()
    has_override = qid in (get_study_state().get("answer_overrides") or {})
    with st.spinner("Generating detailed explanation with Gemini..."):
        res = _execute_explanation_generation(
            copy.deepcopy(question),
            trigger,
            force_regenerate,
            storage_configured,
            has_override,
        )
    return _apply_explanation_job_result(res, question)


@st.fragment(run_every=1.0)
def _render_library_pending_jobs_fragment() -> None:
    """Refresh Explanations library cleanly once background generation finishes."""
    if _commit_completed_background_jobs(None):
        st.rerun()
    jobs = st.session_state.get("bg_explanation_jobs") or {}
    active = sum(1 for j in jobs.values() if not j.get("done"))
    if active == 0:
        st.rerun()
    st.info(f"⏳ {active} explanation(s) still generating in the background — will appear automatically when ready.")


def render_ai_explanation_block(question: dict, attempt: dict | None, explanations: dict[str, dict], key_prefix: str = ""):
    """Render stored Gemini explanation, controls to generate/regenerate, and follow-up Q&A."""
    qid = question["question_id"]
    record = explanations.get(qid)
    ai_error = st.session_state.get("ai_errors", {}).get(qid)
    pending_job = st.session_state.get("bg_explanation_jobs", {}).get(qid)

    st.divider()
    if record:
        trigger_label = "Auto-generated (wrong answer)" if record.get("trigger") == "wrong_answer" else "Generated on demand"
        head_col, btn_col = st.columns([4, 1])
        head_col.markdown("#### ✨ Detailed Explanation")
        if btn_col.button("Regenerate", icon=":material/refresh:", key=f"{key_prefix}regen-{qid}", width="stretch"):
            create_and_store_explanation(question, trigger=record.get("trigger", "correct_answer"), force_regenerate=True)
            st.rerun()
        st.markdown(safe_markdown(record["explanation"]))
        meta_bits = [bit for bit in (record.get("model"), trigger_label) if bit]
        if meta_bits:
            st.caption(" · ".join(meta_bits))
    elif pending_job is not None:
        _render_pending_explanation_fragment(question)
    else:
        if ai_error:
            st.warning(f"Could not generate explanation: {ai_error}")
        is_wrong = attempt is not None and not attempt.get("correct", True)
        label = "Retry detailed explanation" if is_wrong else "Create detailed explanation"
        if st.button(label, icon=":material/auto_awesome:", key=f"{key_prefix}explain-{qid}"):
            trigger = "wrong_answer" if is_wrong else "correct_answer"
            create_and_store_explanation(question, trigger=trigger)
            st.rerun()

    # Interactive Follow-up Tutor Q&A
    followups = st.session_state.setdefault("followup_chats", {}).get(qid, [])
    if explainer.is_configured() or followups:
        with st.expander(f"💬 Ask Gemini a follow-up ({len(followups)})" if followups else "💬 Ask Gemini a follow-up", expanded=bool(followups)):
            for turn in followups:
                st.markdown(f"**You:** {safe_markdown(turn['q'])}")
                st.markdown(safe_markdown(turn["a"]))
                if turn.get("model"):
                    st.caption(turn["model"])
                st.divider()
            with st.form(f"{key_prefix}followup-form-{qid}", clear_on_submit=True):
                q_in = st.text_input(
                    "Follow-up question",
                    placeholder="e.g. Why doesn't the second option apply here?",
                    label_visibility="collapsed",
                )
                if st.form_submit_button("Ask", icon=":material/send:"):
                    if not q_in.strip():
                        st.warning("Type a follow-up question first.")
                    else:
                        try:
                            with st.spinner("Asking Gemini..."):
                                ans_md, f_model = explainer.ask_followup(
                                    question,
                                    (record or {}).get("explanation", ""),
                                    q_in,
                                )
                            st.session_state.setdefault("followup_chats", {}).setdefault(qid, []).append({
                                "q": q_in.strip(),
                                "a": ans_md,
                                "model": f_model,
                            })
                            st.rerun()
                        except Exception as e:
                            st.error(f"Could not answer follow-up: {e}")


def jump_to_flashcard(question: dict) -> None:
    """Navigate straight to a specific question on the Flashcards tab."""
    st.session_state["flashcard_status_filter"] = "All"
    st.session_state["fc_domain_filter"] = "All domains"
    st.session_state["fc_search_query"] = ""
    st.session_state["selected_sections_widget"] = [question["section_name"]]
    st.session_state["pending_jump_qid"] = question["question_id"]
    st.session_state["navbar_selection"] = "Flashcards"
    st.session_state.active_page = "Flashcards"


def render_explanations_page(questions: list[dict], selected_sections: list[str], explanations: dict[str, dict]):
    """Render the saved explanations browser filtered by navbar/sidebar selection."""
    questions_by_id = {q["question_id"]: q for q in questions}

    top_left, top_mid, top_right = st.columns([3.5, 1, 1])
    top_left.subheader("Saved Explanations")
    top_left.caption("Shared library stored in Supabase Storage and common across all users.")
    if top_right.button("Refresh", icon=":material/sync:", width="stretch"):
        explanations = get_explanations(force_refresh=True)
        st.rerun()

    if any(not j.get("done") for j in (st.session_state.get("bg_explanation_jobs") or {}).values()):
        _render_library_pending_jobs_fragment()

    scope_col, source_col = st.columns([2, 1])
    if selected_sections:
        scope = scope_col.radio(
            "Exam filter",
            ["Selected exam(s)", "All exams"],
            horizontal=True,
            key="expl_scope",
        )
    else:
        scope = "All exams"
        scope_col.caption("Showing explanations across all exams (select an exam in the sidebar to filter).")

    source_filter = source_col.selectbox(
        "Created from",
        ["All", "Wrong answers", "Correct answers"],
        key="expl_source_filter",
    )
    search = st.text_input("Search", placeholder="Search question text, explanation, or ID...", key="expl_search").strip().lower()

    records = list(explanations.values())
    if scope == "Selected exam(s)" and selected_sections:
        records = [r for r in records if r.get("section_name") in selected_sections]
    if source_filter == "Wrong answers":
        records = [r for r in records if r.get("trigger") == "wrong_answer"]
    elif source_filter == "Correct answers":
        records = [r for r in records if r.get("trigger") == "correct_answer"]
    if search:
        records = [
            r
            for r in records
            if search in r.get("question_id", "").lower()
            or search in r.get("prompt", "").lower()
            or search in r.get("explanation", "").lower()
            or search in r.get("section_name", "").lower()
        ]

    records.sort(key=lambda r: r.get("updated_at") or r.get("created_at") or "", reverse=True)

    if records:
        top_mid.download_button(
            "Export .md",
            data=explainer.export_explanations_markdown(records),
            file_name="saved_explanations.md",
            mime="text/markdown",
            icon=":material/download:",
            width="stretch",
        )

    if not explanations:
        st.info(
            "No explanations saved yet. Answer a question incorrectly—or click **Create detailed explanation** "
            "after a correct answer—to generate and store one in Supabase Storage."
        )
        return

    if not records:
        st.info("No saved explanations match the current selection.")
        return

    st.caption(f"Showing {len(records)} of {len(explanations)} saved explanation(s)")

    for rec in records:
        qid = rec["question_id"]
        with st.container(border=True):
            meta_col, badge_col = st.columns([3, 1])
            meta_col.caption(f"{rec.get('section_name', '')} · {qid}")
            if rec.get("trigger") == "wrong_answer":
                badge_col.badge("Wrong answer", icon=":material/close:", color="red")
            else:
                badge_col.badge("Correct answer", icon=":material/check:", color="green")

            render_question_prompt(rec.get("prompt", ""))

            correct_answers = rec.get("correct_answers") or []
            if correct_answers:
                st.write("")
                for ans_text in correct_answers:
                    st.markdown(f":green[:material/check_circle:] **{md(ans_text)}**")

            st.divider()
            st.markdown(safe_markdown(rec.get("explanation", "")))

            act_left, act_open, act_mid, act_right = st.columns([2.4, 1, 1, 1])
            updated = (rec.get("updated_at") or "")[:10]
            footer_parts = [p for p in (rec.get("model"), updated) if p]
            if footer_parts:
                act_left.caption(" · ".join(footer_parts))

            if qid in questions_by_id and act_open.button("Card", icon=":material/open_in_new:", key=f"lib-open-{qid}", width="stretch"):
                jump_to_flashcard(questions_by_id[qid])
                st.rerun()

            if qid in questions_by_id and act_mid.button("Regenerate", icon=":material/refresh:", key=f"lib-regen-{qid}", width="stretch"):
                create_and_store_explanation(
                    questions_by_id[qid],
                    trigger=rec.get("trigger", "correct_answer"),
                    force_regenerate=True,
                )
                st.rerun()

            if act_right.button("Delete", icon=":material/delete:", key=f"lib-del-{qid}", width="stretch"):
                st.session_state["expl_confirm_del_qid"] = qid
                st.rerun()

            if st.session_state.get("expl_confirm_del_qid") == qid:
                dw_col, dy_col, dn_col = st.columns([3, 1, 1])
                dw_col.warning("Delete this shared explanation for all users?")
                if dy_col.button("Confirm", type="primary", key=f"lib-del-yes-{qid}", width="stretch"):
                    try:
                        if storage.is_configured():
                            st.session_state.explanations = storage.delete_explanation(qid)
                        else:
                            updated_map = dict(st.session_state.get("explanations", {}))
                            updated_map.pop(qid, None)
                            st.session_state.explanations = updated_map
                        st.session_state.pop("expl_confirm_del_qid", None)
                        _bump_version("_expl_ver")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Could not delete explanation: {e}")
                if dn_col.button("Cancel", key=f"lib-del-no-{qid}", width="stretch"):
                    st.session_state.pop("expl_confirm_del_qid", None)
                    st.rerun()


# ------------------------------------------------
# Cheat Sheets (Flashcard Deck + Generator)
# ------------------------------------------------

def render_cheat_sheets_page(questions: list[dict], selected_sections: list[str], study_state: dict):
    """Render interactive flashcard cheat sheets generated from missed questions or exam rules."""
    questions_by_id = {q["question_id"]: q for q in questions}
    attempts = study_state.get("attempts") or {}
    all_cards = list(study_state.get("cheat_sheets") or [])

    top_left, top_right = st.columns([4, 1])
    top_left.subheader("Flashcard Cheat Sheets")
    if top_right.button("Sync", icon=":material/sync:", key="cs-sync", width="stretch"):
        get_study_state(force_refresh=True)
        st.rerun()

    st.caption(
        "High-yield **Trap → Exam Rule** flashcards distilled from your missed questions or selected exam bank."
    )

    target_sections = selected_sections or sorted({q["section_name"] for q in questions})
    missed_pool = [
        q
        for q in questions
        if q["section_name"] in target_sections
        and q["question_id"] in attempts
        and not attempts[q["question_id"]].get("correct")
    ]
    exam_pool = [q for q in questions if q["section_name"] in target_sections]

    with st.expander("✨ Generate or add cheat sheet flashcards", expanded=not all_cards):
        mode_options = ["From missed questions", "High-yield rules for selected exam(s)"]
        default_idx = 0 if missed_pool else 1
        gen_mode = st.radio(
            "Source",
            mode_options,
            index=default_idx,
            horizontal=True,
            key="cs_gen_mode",
        )
        col_count, col_btn = st.columns([2, 1])
        card_count = col_count.slider("Number of cards", min_value=5, max_value=15, value=10, key="cs_card_count")
        replace_prev = st.checkbox(
            "Replace previous AI cards of this type for selected exam(s)",
            value=False,
            key="cs_replace_prev",
        )

        if gen_mode == "From missed questions":
            st.caption(f"Found **{len(missed_pool)}** missed question(s) in the current exam selection.")
        else:
            st.caption(f"Samples up to 35 questions across **{', '.join(target_sections)}**.")

        if st.button("Generate Cheat Sheet Cards", type="primary", icon=":material/auto_awesome:", key="cs_gen_btn"):
            if gen_mode == "From missed questions":
                if not missed_pool:
                    st.warning("No missed questions yet in the selected exam(s). Answer some questions first or switch to 'High-yield rules'.")
                    source_qs = []
                else:
                    source_qs = missed_pool
                src_key = "missed_questions"
            else:
                rng = random.Random()
                source_qs = rng.sample(exam_pool, min(35, len(exam_pool))) if exam_pool else []
                src_key = "exam_overview"

            if source_qs:
                try:
                    with st.spinner("Building cheat sheet flashcards with Gemini..."):
                        new_cards, _ = explainer.generate_cheat_sheet(
                            target_sections,
                            source_qs,
                            questions_by_id,
                            mode=src_key,
                            count=card_count,
                        )
                    _mutate_study_state(
                        storage.add_cheat_sheet_cards,
                        new_cards,
                        replace_sections=target_sections if replace_prev else None,
                        replace_source=src_key if replace_prev else None,
                    )
                    st.session_state.cheat_index = 0
                    st.session_state.cheat_flipped = {}
                    st.success(f"Added {len(new_cards)} cheat sheet flashcard(s).")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not generate cheat sheet: {e}")

        st.divider()
        with st.form("cs_manual_form", clear_on_submit=True):
            st.markdown("**Add a custom card**")
            c_sec = st.selectbox("Exam", sorted({q["section_name"] for q in questions}), key="cs_manual_sec")
            c_topic = st.text_input("Topic", placeholder="e.g., Dataflow vs Dataproc")
            c_front = st.text_area("Front (Trap / Trigger)", height=70)
            c_back = st.text_area("Back (Exam Rule / Fix)", height=90)
            c_kw = st.text_input("Keywords (comma-separated)", placeholder="Dataflow, RunInference, streaming")
            if st.form_submit_button("Add Card", icon=":material/add:"):
                if not c_front.strip() or not c_back.strip():
                    st.warning("Both Front and Back text are required.")
                else:
                    manual_card = {
                        "card_id": f"cs-{uuid.uuid4().hex[:10]}",
                        "section_name": c_sec,
                        "topic": c_topic.strip() or "Custom Note",
                        "front": c_front.strip(),
                        "back": c_back.strip(),
                        "keywords": [k.strip() for k in c_kw.split(",") if k.strip()][:6],
                        "question_ids": [],
                        "source": "manual",
                        "model": "manual",
                        "mastered": False,
                        "created_at": "",
                    }
                    _mutate_study_state(storage.add_cheat_sheet_cards, [manual_card])
                    st.rerun()

    if not all_cards:
        st.info("No cheat sheet cards yet. Generate one with Gemini above or add a custom card.")
        return

    # Filter controls
    f1, f2, f3, f4 = st.columns([2, 2, 1.5, 1.5])
    scope_opts = ["Selected exam(s)", "All exams"] if selected_sections else ["All exams"]
    scope_choice = f1.selectbox("Exam scope", scope_opts, key="cs_scope")
    scoped_cards = [
        c for c in all_cards
        if scope_choice == "All exams" or not selected_sections or c.get("section_name") in selected_sections
    ]
    topics = ["All topics"] + sorted({c.get("topic") or "General" for c in scoped_cards})
    topic_choice = f2.selectbox("Topic", topics, key="cs_topic_filter")
    status_choice = f3.selectbox("Review status", ["All", "Needs review", "Mastered"], key="cs_status_filter")
    view_mode = f4.selectbox("View", ["Deck", "List"], key="cs_view_mode")
    cs_search = st.text_input(
        "Search cheat sheets",
        placeholder="Filter cards by trap, rule, or keyword...",
        key="cs_search",
    ).strip().lower()

    cards = scoped_cards
    if topic_choice != "All topics":
        cards = [c for c in cards if (c.get("topic") or "General") == topic_choice]
    if status_choice == "Needs review":
        cards = [c for c in cards if not c.get("mastered")]
    elif status_choice == "Mastered":
        cards = [c for c in cards if c.get("mastered")]
    if cs_search:
        cards = [
            c for c in cards
            if cs_search in str(c.get("topic") or "").lower()
            or cs_search in str(c.get("front") or "").lower()
            or cs_search in str(c.get("back") or "").lower()
            or any(cs_search in str(kw).lower() for kw in (c.get("keywords") or []))
        ]

    if not cards:
        st.info("No cheat sheet cards match these filters.")
        return

    mastered_n = sum(1 for c in cards if c.get("mastered"))
    bar_col, exp_col, shuffle_col, clear_col = st.columns([3, 1, 1, 1])
    bar_col.caption(f"Showing {len(cards)} card(s) · {mastered_n} mastered")
    exp_col.download_button(
        "Export .md",
        data=explainer.export_cheat_sheets_markdown(cards),
        file_name="cheat_sheet_cards.md",
        mime="text/markdown",
        icon=":material/download:",
        width="stretch",
        key="cs_export_md",
    )
    if shuffle_col.button("Shuffle", icon=":material/shuffle:", key="cs_shuffle", width="stretch"):
        order_ids = [c["card_id"] for c in cards]
        random.shuffle(order_ids)
        st.session_state.cheat_order = order_ids
        st.session_state.cheat_index = 0
        st.rerun()
    if clear_col.button("Clear", icon=":material/delete_sweep:", key="cs_clear_ask", width="stretch"):
        st.session_state.cs_confirm_clear = True

    if st.session_state.get("cs_confirm_clear"):
        warn_col, yes_col, no_col = st.columns([4, 1, 1])
        warn_col.warning("Delete all cheat sheet cards in the current exam scope?")
        if yes_col.button("Confirm", type="primary", key="cs_clear_yes", width="stretch"):
            sec_target = selected_sections if (scope_choice == "Selected exam(s)" and selected_sections) else None
            _mutate_study_state(storage.clear_cheat_sheets, sec_target)
            st.session_state.cs_confirm_clear = False
            st.session_state.cheat_index = 0
            st.rerun()
        if no_col.button("Cancel", key="cs_clear_no", width="stretch"):
            st.session_state.cs_confirm_clear = False
            st.rerun()

    if st.session_state.get("cheat_order"):
        pos = {cid: idx for idx, cid in enumerate(st.session_state.cheat_order)}
        cards = sorted(cards, key=lambda c: pos.get(c["card_id"], 10**9))

    if view_mode == "List":
        grouped: dict[str, list[dict]] = {}
        for c in cards:
            grouped.setdefault(c.get("topic") or "General", []).append(c)
        for topic_name, group_cards in grouped.items():
            with st.expander(f"{topic_name} ({len(group_cards)})", expanded=True):
                for c in group_cards:
                    cid = c["card_id"]
                    with st.container(border=True):
                        h_l, h_r = st.columns([4, 1])
                        h_l.caption(f"{c.get('section_name', '')} · {c.get('source', '')}")
                        if c.get("mastered"):
                            h_r.badge("Mastered", icon=":material/check:", color="green")
                        else:
                            h_r.badge("Needs review", icon=":material/school:", color="violet")
                        st.markdown(f"**Trap / Trigger:** {md(c['front'])}")
                        st.markdown(f"**Rule / Fix:** {md(c['back'])}")
                        if c.get("keywords"):
                            st.caption("Keywords: " + " · ".join(c["keywords"]))
                        _render_cheat_card_actions(c, questions_by_id, key_prefix=f"list-{cid}-")
        return

    # Interactive Flashcard Deck mode
    idx = min(st.session_state.get("cheat_index", 0), len(cards) - 1)
    st.session_state.cheat_index = idx
    card = cards[idx]
    cid = card["card_id"]
    flipped_map = st.session_state.setdefault("cheat_flipped", {})
    is_flipped = bool(flipped_map.get(cid, False))

    st.progress((idx + 1) / len(cards), text=f"Card {idx + 1} of {len(cards)}")

    with st.container(border=True):
        meta_l, meta_r = st.columns([3, 1])
        meta_l.caption(f"{card.get('section_name', '')} · {card.get('topic', 'General')}")
        if card.get("mastered"):
            meta_r.badge("Mastered", icon=":material/check:", color="green")
        else:
            meta_r.badge("Needs review", icon=":material/school:", color="violet")

        st.markdown("##### 🎯 Exam Trap / Scenario")
        st.markdown(md(card["front"]))
        if card.get("keywords"):
            st.caption("Trigger keywords: " + " · ".join(f"`{kw}`" for kw in card["keywords"]))

        st.write("")
        flip_label = "Hide Rule" if is_flipped else "Flip Card (Reveal Rule)"
        if st.button(flip_label, type="primary" if not is_flipped else "secondary", icon=":material/flip:", key=f"flip-{cid}"):
            flipped_map[cid] = not is_flipped
            st.rerun()

        if is_flipped:
            st.divider()
            st.markdown("##### ✅ Exam Rule & Distinction")
            st.markdown(md(card["back"]))

        st.divider()
        _render_cheat_card_actions(card, questions_by_id, key_prefix=f"deck-{cid}-")

    p_col, _, n_col = st.columns([1, 2, 1])
    if p_col.button("Previous card", icon=":material/arrow_back:", disabled=idx == 0, width="stretch", key="cs_prev"):
        st.session_state.cheat_index = idx - 1
        st.rerun()
    if n_col.button("Next card", icon=":material/arrow_forward:", icon_position="right", disabled=idx >= len(cards) - 1, width="stretch", key="cs_next"):
        st.session_state.cheat_index = idx + 1
        st.rerun()


def _render_cheat_card_actions(card: dict, questions_by_id: dict[str, dict], key_prefix: str):
    cid = card["card_id"]
    qids = [qid for qid in (card.get("question_ids") or []) if qid in questions_by_id]
    cols = st.columns([2, 1, 1])
    if qids:
        q_links = cols[0].columns(len(qids))
        for q_idx, qid in enumerate(qids):
            if q_links[q_idx].button(qid, icon=":material/open_in_new:", key=f"{key_prefix}jump-{qid}", width="stretch"):
                jump_to_flashcard(questions_by_id[qid])
                st.rerun()
    master_lbl = "Unmark mastered" if card.get("mastered") else "Mark mastered"
    if cols[1].button(master_lbl, icon=":material/done:", key=f"{key_prefix}mast", width="stretch"):
        _mutate_study_state(storage.toggle_cheat_card_mastered, cid)
        st.rerun()
    if cols[2].button("Delete", icon=":material/delete:", key=f"{key_prefix}del", width="stretch"):
        _mutate_study_state(storage.delete_cheat_card, cid)
        st.rerun()


# ------------------------------------------------
# Practice Exam Mode
# ------------------------------------------------

def _format_remaining(seconds_left: float) -> str:
    secs = max(0, int(round(seconds_left)))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{rem:02d}"
    return f"{mins:02d}:{rem:02d}"


def _render_exam_history(history: list[dict]):
    if not history:
        return
    st.subheader("Past Attempts")
    for idx, entry in enumerate(history[:15]):
        pct = entry.get("pct", 0)
        badge_color = "green" if pct >= 70 else "red"
        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 1, 1])
            c1.markdown(f"**{', '.join(entry.get('sections') or [])}**")
            c1.caption(f"{(entry.get('submitted_at') or '')[:16].replace('T', ' ')} UTC · {entry.get('minutes_used', 0)} min" + (" · timed out" if entry.get("auto_submitted") else ""))
            c2.metric("Score", f"{pct}%", f"{entry.get('correct', 0)}/{entry.get('total', 0)}")
            c3.badge("Pass (70%+)" if pct >= 70 else "Below 70%", color=badge_color)
            by_dom = entry.get("by_domain") or {}
            if by_dom:
                with st.expander("Section breakdown", expanded=False):
                    for dom, counts in by_dom.items():
                        c_ok, c_tot = counts[0], counts[1]
                        dpct = round(c_ok * 100 / c_tot) if c_tot else 0
                        st.progress(c_ok / c_tot if c_tot else 0, text=f"{dom}: {c_ok}/{c_tot} ({dpct}%)")


def render_practice_exam_page(questions: list[dict], selected_sections: list[str], study_state: dict, explanations: dict[str, dict]):
    """Render Practice Exam setup, active timed exam runner, or submitted results review."""
    questions_by_id = {q["question_id"]: q for q in questions}
    exam_session = study_state.get("exam_session")
    history = study_state.get("exam_history") or []

    # Auto-submit if an active exam's clock has expired
    if exam_session and exam_session.get("submitted_at") is None and time.time() >= float(exam_session["ends_at"]):
        updated, hist_entry, answered = practice_exam.score_exam(exam_session, questions_by_id, auto_submitted=True)
        _mutate_study_state(storage.record_exam_submission, updated, hist_entry, answered)
        st.session_state.pop("state_key", None)
        st.warning("Time ran out — your practice exam was submitted automatically.")
        exam_session = updated

    if not exam_session:
        _render_exam_setup(questions, selected_sections, study_state, history)
    elif exam_session.get("submitted_at") is None:
        _render_exam_active(exam_session, questions_by_id)
    else:
        _render_exam_results(exam_session, questions_by_id, explanations, history)


@st.cache_resource
def _get_exam_timer_component():
    return st.components.v2.component(
        "exam_timer_bridge",
        html='<div id="pe-timer" class="pe-timer">⏱ --:--</div>',
        css="""
:host {
  display: inline-block;
  font-family: inherit;
}
.pe-timer {
  font-size: 1.35rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  padding: 4px 10px;
  border-radius: 8px;
  border: 1px solid color-mix(in srgb, currentColor 20%, transparent);
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.pe-timer.pe-warn {
  color: #d97706;
  border-color: rgba(217, 119, 6, 0.45);
  background: rgba(217, 119, 6, 0.12);
}
.pe-timer.pe-danger {
  color: #dc2626;
  border-color: rgba(220, 38, 38, 0.45);
  background: rgba(220, 38, 38, 0.14);
}
""",
        js="""
export default function(component) {
  const { data, parentElement, setTriggerValue } = component;
  const el = parentElement.getElementById('pe-timer');
  if (!el || !data || typeof data.ends_at !== 'number') return;

  if (!window.__certExamTimer) {
    window.__certExamTimer = { expiredForId: null, timerId: null };
  }
  const st = window.__certExamTimer;
  if (st.timerId !== null) {
    clearInterval(st.timerId);
    st.timerId = null;
  }

  function formatSec(totalSec) {
    const secs = Math.max(0, Math.round(totalSec));
    const hrs = Math.floor(secs / 3600);
    const mins = Math.floor((secs % 3600) / 60);
    const rem = secs % 60;
    const pad = (n) => String(n).padStart(2, '0');
    return hrs > 0 ? `${hrs}:${pad(mins)}:${pad(rem)}` : `${pad(mins)}:${pad(rem)}`;
  }

  function tick() {
    const left = Math.max(0, data.ends_at - Date.now() / 1000);
    el.textContent = `⏱ ${formatSec(left)}`;
    el.classList.remove('pe-warn', 'pe-danger');
    if (left <= 180) {
      el.classList.add('pe-danger');
    } else if (left <= 600) {
      el.classList.add('pe-warn');
    }
    if (left <= 0 && st.expiredForId !== data.exam_id) {
      st.expiredForId = data.exam_id;
      setTriggerValue('expired', { exam_id: data.exam_id, at: Date.now() });
    }
  }

  tick();
  st.timerId = setInterval(tick, 1000);
  return () => {
    if (st.timerId !== null) {
      clearInterval(st.timerId);
      st.timerId = null;
    }
  };
}
""",
    )


def _render_exam_setup(questions: list[dict], selected_sections: list[str], study_state: dict, history: list[dict]):
    st.subheader("Timed Practice Exam")
    st.caption(
        "Simulates exam conditions: weighted random draw across domains, live countdown timer, mark-for-review, "
        "and no answer feedback until you submit."
    )

    all_sections = sorted({q["section_name"] for q in questions})
    default_exam = selected_sections if selected_sections else all_sections[:1]
    chosen_exams = st.multiselect("Exam(s) to include", all_sections, default=default_exam, key="pe_exams")
    if not chosen_exams:
        st.info("Select at least one exam to configure a practice test.")
        _render_exam_history(history)
        return

    pool_count = sum(1 for q in questions if q["section_name"] in set(chosen_exams))
    spec = practice_exam.recommended_exam_spec(chosen_exams)
    full_n = int(spec["full_questions"])
    full_min = int(spec["duration_min"])
    half_n = int(spec["half_questions"])
    half_min = int(spec["half_duration_min"])

    st.caption(spec["summary"])
    presets = {
        f"Full Exam ({full_n} questions · {full_min} min)": (full_n, full_min),
        f"Half Exam ({half_n} questions · {half_min} min)": (half_n, half_min),
        "Quick Sprint (10 questions · 25 min)": (10, 25),
        "Custom": None,
    }
    if st.session_state.get("pe_preset") not in presets:
        st.session_state["pe_preset"] = next(iter(presets))
    preset_label = st.radio("Length", list(presets.keys()), index=0, horizontal=True, key="pe_preset")
    if presets[preset_label] is not None:
        req_n, req_min = presets[preset_label]
        actual_n = min(req_n, pool_count)
    elif pool_count <= 5:
        actual_n = pool_count
        req_min = st.number_input("Time limit (minutes)", min_value=5, max_value=360, value=max(10, int(actual_n * 2)), step=5, key="pe_custom_min")
    else:
        c1, c2 = st.columns(2)
        actual_n = c1.number_input("Questions", min_value=5, max_value=pool_count, value=min(full_n, pool_count), step=5, key="pe_custom_n")
        req_min = c2.number_input("Time limit (minutes)", min_value=5, max_value=360, value=max(10, int(actual_n * 2)), step=5, key="pe_custom_min")
    st.caption("Unanswered questions are used first; answered ones are only added once all unanswered questions are used up.")

    plan = practice_exam.build_exam_plan(questions, chosen_exams, actual_n)
    with st.expander(f"How the {actual_n} questions are drawn (pool: {pool_count})", expanded=False):
        for row in plan:
            wt = f" (~{row['weight']:g}%)" if row["weight"] > 0 and len(chosen_exams) == 1 else ""
            st.write(f"- **{row['label']}**{wt}: **{row['target']}** of {row['available']}")

    if st.button("Start Practice Exam", type="primary", icon=":material/timer:", key="pe_start"):
        session = practice_exam.create_exam_session(
            questions,
            chosen_exams,
            total_n=actual_n,
            duration_min=req_min,
            prioritize_unseen_or_wrong=True,
            attempts=study_state.get("attempts") or {},
        )
        _mutate_study_state(storage.save_exam_session, session)
        st.rerun()

    st.divider()
    _render_exam_history(history)


def _render_exam_active(exam_session: dict, questions_by_id: dict[str, dict]):
    qids = [qid for qid in exam_session.get("question_ids", []) if qid in questions_by_id]
    if not qids:
        _mutate_study_state(storage.save_exam_session, None)
        st.rerun()

    idx = min(max(0, int(exam_session.get("index", 0))), len(qids) - 1)
    answers = dict(exam_session.get("answers") or {})
    marked = set(exam_session.get("marked") or [])
    remaining = float(exam_session["ends_at"]) - time.time()
    answered_count = sum(1 for qid in qids if answers.get(qid))

    # Top status bar with live client-side countdown timer
    t_col, p_col, s_col, a_col = st.columns([2, 2, 1.5, 1.2])
    with t_col:
        timer_comp = _get_exam_timer_component()
        timer_res = timer_comp(
            key="exam_timer_bridge",
            data={"ends_at": float(exam_session["ends_at"]), "exam_id": exam_session["id"]},
            on_expired_change=lambda: None,
        )
        expired_evt = getattr(timer_res, "expired", None)
        if isinstance(expired_evt, dict) and expired_evt.get("exam_id") == exam_session["id"] and time.time() >= float(exam_session["ends_at"]):
            st.rerun()
        st.caption(f"Initial remaining: {_format_remaining(remaining)}")
    p_col.caption(f"{answered_count} / {len(qids)} answered · {len(marked)} marked")
    if s_col.button("Submit exam", type="primary", icon=":material/check:", key="pe_submit_ask", width="stretch"):
        unanswered = len(qids) - answered_count
        if unanswered == 0 and not marked:
            _flush_background_saves()
            latest_session = get_study_state().get("exam_session") or exam_session
            updated, hist_entry, answered_recs = practice_exam.score_exam(latest_session, questions_by_id)
            _mutate_study_state(storage.record_exam_submission, updated, hist_entry, answered_recs)
            st.session_state.pop("state_key", None)
            st.rerun()
        st.session_state.pe_confirm_submit = True
    if a_col.button("Abandon", icon=":material/close:", key="pe_abandon_ask", width="stretch"):
        st.session_state.pe_confirm_abandon = True

    if st.session_state.get("pe_confirm_submit"):
        unanswered = len(qids) - answered_count
        w_col, y_col, n_col = st.columns([4, 1, 1])
        w_col.warning(f"Submit now? {unanswered} unanswered · {len(marked)} marked for review.")
        if y_col.button("Confirm", type="primary", key="pe_submit_yes", width="stretch"):
            st.session_state.pe_confirm_submit = False
            _flush_background_saves()
            latest_session = get_study_state().get("exam_session") or exam_session
            updated, hist_entry, answered_recs = practice_exam.score_exam(latest_session, questions_by_id)
            _mutate_study_state(storage.record_exam_submission, updated, hist_entry, answered_recs)
            st.session_state.pop("state_key", None)
            st.rerun()
        if n_col.button("Keep going", key="pe_submit_no", width="stretch"):
            st.session_state.pe_confirm_submit = False
            st.rerun()

    if st.session_state.get("pe_confirm_abandon"):
        w_col, y_col, n_col = st.columns([4, 1, 1])
        w_col.warning("Discard this in-progress practice exam?")
        if y_col.button("Discard", type="primary", key="pe_abandon_yes", width="stretch"):
            st.session_state.pe_confirm_abandon = False
            _flush_background_saves()
            _mutate_study_state(storage.discard_exam_session, questions_by_id=questions_by_id)
            st.session_state.pop("state_key", None)
            st.rerun()
        if n_col.button("Cancel", key="pe_abandon_no", width="stretch"):
            st.session_state.pe_confirm_abandon = False
            st.rerun()

    # Compact question navigator grid
    with st.expander("Question navigator", expanded=False):
        for row_start in range(0, len(qids), 10):
            row_cols = st.columns(10)
            for offset in range(10):
                q_idx = row_start + offset
                if q_idx >= len(qids):
                    break
                qid_i = qids[q_idx]
                prefix = "⚑ " if qid_i in marked else ("✓ " if answers.get(qid_i) else "")
                btn_type = "primary" if q_idx == idx else "secondary"
                if row_cols[offset].button(f"{prefix}{q_idx + 1}", key=f"pe-nav-{q_idx}", type=btn_type, width="stretch"):
                    updated = dict(exam_session, index=q_idx)
                    start_background_exam_save(updated)
                    st.rerun()

    # Active question card
    qid = qids[idx]
    q = questions_by_id[qid]
    correct_count = sum(1 for a in q["answers"] if a["isCorrect"])
    multi = correct_count > 1

    # Stable answer order per exam session + question
    ans_seed = f"{exam_session['id']}-{qid}"
    shuffled_answers = random.Random(ans_seed).sample(q["answers"], len(q["answers"]))
    saved_sel = list(answers.get(qid) or [])

    st.progress((idx + 1) / len(qids), text=f"Question {idx + 1} of {len(qids)}")

    with st.container(border=True):
        h_l, h_r = st.columns([3, 1])
        h_l.caption(f"{q['section_name']} · Question {idx + 1}")
        mark_label = "Marked" if qid in marked else "Mark for review"
        if h_r.button(mark_label, icon=":material/flag:", type="primary" if qid in marked else "secondary", key=f"pe-mark-{qid}", width="stretch"):
            new_marked = set(marked)
            if qid in new_marked:
                new_marked.remove(qid)
            else:
                new_marked.add(qid)
            updated = dict(exam_session, marked=sorted(new_marked))
            start_background_exam_save(updated)
            st.rerun()

        if multi:
            st.badge(f"Select {correct_count}", icon=":material/checklist:", color="violet")
        render_question_prompt(q["prompt"])
        st.write("")

        if multi:
            new_sel = [
                a["text"]
                for a in shuffled_answers
                if st.checkbox(md(a["text"]), value=(a["text"] in saved_sel), key=f"pe-cb-{exam_session['id']}-{qid}-{a['text']}")
            ]
        else:
            opt_texts = [a["text"] for a in shuffled_answers]
            cur_idx = opt_texts.index(saved_sel[0]) if saved_sel and saved_sel[0] in opt_texts else None
            picked = st.radio(
                "Your answer",
                opt_texts,
                index=cur_idx,
                format_func=md,
                key=f"pe-rad-{exam_session['id']}-{qid}",
                label_visibility="collapsed",
            )
            new_sel = [picked] if picked else []

        if set(new_sel) != set(saved_sel):
            if new_sel:
                answers[qid] = new_sel
            else:
                answers.pop(qid, None)
            updated = dict(exam_session, answers=answers)
            start_background_exam_save(updated, question=q, selected=new_sel)
            st.rerun()

    prev_col, _, next_col = st.columns([1, 2, 1])
    if prev_col.button("Previous", icon=":material/arrow_back:", disabled=idx == 0, width="stretch", key="pe_prev", shortcut="P"):
        updated = dict(exam_session, index=idx - 1)
        start_background_exam_save(updated)
        st.rerun()
    if next_col.button("Next", icon=":material/arrow_forward:", icon_position="right", disabled=idx >= len(qids) - 1, width="stretch", key="pe_next", shortcut="N"):
        updated = dict(exam_session, index=idx + 1)
        start_background_exam_save(updated)
        st.rerun()


def _render_exam_results(exam_session: dict, questions_by_id: dict[str, dict], explanations: dict[str, dict], history: list[dict]):
    res = exam_session.get("result") or {}
    pct = res.get("pct", 0)
    correct_n = res.get("correct", 0)
    total_n = res.get("total", 0)
    mins_used = res.get("minutes_used", 0)

    if pct >= 70:
        st.success(f"**{pct}% ({correct_n}/{total_n} correct)** — Above the 70% target benchmark! Time used: {mins_used} min.", icon="🎉")
    else:
        st.error(f"**{pct}% ({correct_n}/{total_n} correct)** — Below the 70% target benchmark. Review missed questions below. Time used: {mins_used} min.", icon="📊")

    if st.button("Start a New Practice Exam", type="primary", icon=":material/replay:", key="pe_new"):
        _mutate_study_state(storage.save_exam_session, None)
        st.rerun()

    by_dom = res.get("by_domain") or {}
    if by_dom:
        st.subheader("Breakdown by Domain")
        for dom, counts in by_dom.items():
            c_ok, c_tot = counts[0], counts[1]
            dpct = round(c_ok * 100 / c_tot) if c_tot else 0
            st.progress(c_ok / c_tot if c_tot else 0, text=f"{dom}: {c_ok}/{c_tot} ({dpct}%)")

    st.subheader("Review Answers")
    qids = [qid for qid in exam_session.get("question_ids", []) if qid in questions_by_id]
    user_answers = exam_session.get("answers") or {}
    marked = set(exam_session.get("marked") or [])

    wrong_ids = [
        qid for qid in qids
        if set(user_answers.get(qid) or []) != {a["text"] for a in questions_by_id[qid]["answers"] if a["isCorrect"]}
    ]
    missing_wrong_ids = [qid for qid in wrong_ids if qid not in explanations]
    if missing_wrong_ids:
        if st.button(
            f"Explain all {len(missing_wrong_ids)} missed question(s) with Gemini",
            icon=":material/auto_awesome:",
            key="pe_batch_explain_wrong",
        ):
            if not explainer.is_configured():
                st.warning("GEMINI_API_KEY is not configured.")
            else:
                storage_configured = storage.is_configured()
                overrides = get_study_state().get("answer_overrides") or {}
                prog = st.progress(0.0, text=f"Generating explanations 0 / {len(missing_wrong_ids)}...")

                def _gen_one(target_qid: str) -> dict:
                    q_snap = copy.deepcopy(questions_by_id[target_qid])
                    return _execute_explanation_generation(
                        q_snap,
                        "wrong_answer",
                        False,
                        storage_configured,
                        target_qid in overrides,
                    )

                done_n = 0
                with ThreadPoolExecutor(max_workers=3) as pool:
                    results = []
                    for res in pool.map(_gen_one, missing_wrong_ids):
                        results.append(res)
                        done_n += 1
                        prog.progress(done_n / len(missing_wrong_ids), text=f"Generated {done_n} / {len(missing_wrong_ids)}...")
                for res in results:
                    _apply_explanation_job_result(res, questions_by_id[res["question_id"]])
                prog.empty()
                st.rerun()

    rev_filter = st.radio(
        "Filter review",
        [f"All ({len(qids)})", f"Wrong or skipped ({len(wrong_ids)})", f"Marked ({len(marked)})"],
        horizontal=True,
        key="pe_rev_filter",
    )
    if rev_filter.startswith("Wrong"):
        show_ids = wrong_ids
    elif rev_filter.startswith("Marked"):
        show_ids = [qid for qid in qids if qid in marked]
    else:
        show_ids = qids

    for idx_pos, qid in enumerate(show_ids, start=1):
        q = questions_by_id[qid]
        picked = set(user_answers.get(qid) or [])
        correct_set = {a["text"] for a in q["answers"] if a["isCorrect"]}
        is_ok = bool(picked) and picked == correct_set
        q_num = qids.index(qid) + 1

        with st.container(border=True):
            c_l, c_r = st.columns([3, 1])
            c_l.caption(f"Exam #{q_num} · {q['section_name']} · {qid}")
            if is_ok:
                c_r.badge("Correct", icon=":material/check:", color="green")
            elif picked:
                c_r.badge("Incorrect", icon=":material/close:", color="red")
            else:
                c_r.badge("Skipped", icon=":material/remove:", color="gray")

            render_question_prompt(q["prompt"])
            st.write("")
            for a in q["answers"]:
                was_picked = a["text"] in picked
                icon = (
                    ":green[:material/check_circle:]"
                    if a["isCorrect"]
                    else ":red[:material/cancel:]"
                    if was_picked
                    else ":gray[:material/radio_button_unchecked:]"
                )
                txt = md(a["text"])
                st.markdown(f"{icon} {f'**{txt}**' if a['isCorrect'] else txt}" + (" — *your answer*" if was_picked else ""))
                if a["explanation"]:
                    st.caption(md(a["explanation"]))

            render_ai_explanation_block(q, {"correct": is_ok}, explanations, key_prefix=f"pe-rev-{idx_pos}-")

    st.divider()
    _render_exam_history(history)


# ------------------------------------------------
# Analytics & Readiness Dashboard
# ------------------------------------------------

def render_analytics_page(
    questions: list[dict],
    selected_sections: list[str],
    study_state: dict,
    explanations: dict[str, dict],
):
    """Render domain readiness, momentum, question-type splits, and weak-topic analytics."""
    st.subheader("Performance & Exam Readiness")
    all_sections = sorted({q["section_name"] for q in questions})
    target_sections = selected_sections or all_sections
    scope_label = ", ".join(target_sections) if len(target_sections) <= 2 else f"{len(target_sections)} exams selected"
    st.caption(f"Analyzing **{scope_label}** · Target pass benchmark: **70%**")

    data = _get_cached_analytics(questions, study_state, explanations, target_sections)

    # Top KPI row
    k1, k2, k3, k4 = st.columns(4)
    if data["readiness_pct"] is not None:
        delta = data["readiness_delta"]
        k1.metric(
            "Exam Readiness",
            f"{data['readiness_pct']:.0f}%",
            f"{delta:+.1f}% vs 70%",
        )
    else:
        k1.metric("Exam Readiness", "—", "Need 3+ answers")

    k2.metric(
        "Overall Accuracy",
        f"{data['overall_pct']:.0f}%" if data["overall_pct"] is not None else "—",
        f"{data['correct_count']}/{data['answered_count']} answered" if data["answered_count"] else "0 answered",
    )
    k3.metric(
        "Last 10 / Last 25",
        f"{data['last_10_pct']:.0f}%" if data["last_10_pct"] is not None else "—",
        f"Last 25: {data['last_25_pct']:.0f}%" if data["last_25_pct"] is not None else None,
    )
    k4.metric(
        "Bank Coverage",
        f"{data['coverage_pct']:.1f}%",
        f"{data['answered_count']}/{data['total_questions']}",
    )
    st.caption(data["readiness_basis"])

    # Focus Next actionable recommendation
    focus = data["focus_next"]
    if focus:
        with st.container(border=True):
            f_left, f_mid, f_right = st.columns([2.8, 1.2, 1.2])
            acc_txt = (
                f"{focus['accuracy_pct']:.0f}% accuracy ({focus['correct']}/{focus['answered']})"
                if focus["accuracy_pct"] is not None
                else "not practised yet"
            )
            wt_txt = f"~{focus['weight']:g}% of exam · " if focus["weight"] > 0 else ""
            f_left.markdown(f"**🎯 Focus Next: {focus['label']}**")
            f_left.caption(f"{wt_txt}{acc_txt} · {focus['answered']}/{focus['total']} answered")
            if f_mid.button("Drill Domain", icon=":material/school:", key="an_drill_domain", width="stretch"):
                if selected_sections:
                    st.session_state["selected_sections_widget"] = list(selected_sections)
                else:
                    st.session_state["selected_sections_widget"] = all_sections[:1]
                if len(target_sections) == 1 and target_sections[0] in practice_exam.EXAM_DOMAINS:
                    st.session_state["fc_domain_filter"] = focus["label"]
                st.session_state["flashcard_status_filter"] = "All"
                st.session_state["fc_study_order"] = storage.VALID_STUDY_ORDERS[1]
                st.session_state["navbar_selection"] = "Flashcards"
                st.session_state.active_page = "Flashcards"
                st.rerun()
            if data["wrong_count"] > 0:
                if f_right.button("Drill Wrong Cards", type="primary", icon=":material/target:", key="an_drill_wrong", width="stretch"):
                    st.session_state["flashcard_status_filter"] = "Wrong"
                    st.session_state["navbar_selection"] = "Flashcards"
                    st.session_state.active_page = "Flashcards"
                    st.rerun()
            elif data["due_count"] > 0:
                if f_right.button(f"Review Due ({data['due_count']})", type="primary", icon=":material/schedule:", key="an_drill_due", width="stretch"):
                    st.session_state["flashcard_status_filter"] = "Due for Review"
                    st.session_state["navbar_selection"] = "Flashcards"
                    st.session_state.active_page = "Flashcards"
                    st.rerun()
            else:
                if f_right.button("Practice Exam", type="primary", icon=":material/timer:", key="an_go_exam", width="stretch"):
                    st.session_state["navbar_selection"] = "Practice Exam"
                    st.session_state.active_page = "Practice Exam"
                    st.rerun()

    # Momentum, Streaks, and Choice-Type Breakdown
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Streak", f"{data['current_streak']}", f"Best: {data['best_streak']}")
    m2.metric("Recovered", f"{data['recovered_count']}", "Missed → fixed")
    m3.metric(
        "Wrong / Due",
        f"{data['wrong_count']} / {data['due_count']}",
        f"{data['wrong_with_expl']} explained · {data['bookmarked_count']} saved" if data["wrong_count"] or data["due_count"] else f"{data['bookmarked_count']} bookmarked",
    )
    m4.metric("Study Velocity", f"{data['answered_7d']} (7d)", f"{data['answered_today']} today · {data['active_days']}d active")

    # Single-choice vs Multi-select split & Cheat Sheet Mastery
    cs_stats = data["choice_type_stats"]
    sc = cs_stats.get("multiple_choice", {})
    ms = cs_stats.get("multiple_select", {})
    c_left, c_mid, c_right = st.columns(3)
    c_left.metric(
        "Single-Answer Accuracy",
        f"{sc['accuracy_pct']:.0f}%" if sc.get("accuracy_pct") is not None else "—",
        f"{sc.get('correct', 0)}/{sc.get('answered', 0)} answered",
    )
    c_mid.metric(
        "Multi-Select Accuracy",
        f"{ms['accuracy_pct']:.0f}%" if ms.get("accuracy_pct") is not None else "—",
        f"{ms.get('correct', 0)}/{ms.get('answered', 0)} answered",
    )
    c_right.metric(
        "Cheat Sheet Mastery",
        f"{data['cheat_cards_mastered']}/{data['cheat_cards_total']}",
        "Cards marked mastered",
    )

    # Domain / Section Breakdown
    if data["domain_rows"]:
        st.subheader("Domain & Section Breakdown")
        for row in data["domain_rows"]:
            wt_badge = f" (~{row['weight']:g}%)" if row["weight"] > 0 else ""
            if row["accuracy_pct"] is None:
                status_txt = "Untested"
                bar_val = 0.0
            else:
                bar_val = row["accuracy"]
                if not row["calibrated"]:
                    status_txt = f"{row['accuracy_pct']:.0f}% (low sample: {row['answered']})"
                elif row["accuracy_pct"] >= 75:
                    status_txt = f"{row['accuracy_pct']:.0f}% · Ready"
                elif row["accuracy_pct"] >= 60:
                    status_txt = f"{row['accuracy_pct']:.0f}% · Borderline"
                else:
                    status_txt = f"{row['accuracy_pct']:.0f}% · Needs work"
            st.progress(
                bar_val,
                text=f"**{row['label']}**{wt_badge} — {status_txt} · {row['answered']}/{row['total']} ({row['coverage_pct']:.0f}% covered)",
            )

    # Trend Charts
    if data["rolling_series"] or any(d["Answered"] > 0 for d in data["daily_activity"]):
        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("**Rolling 10-Question Accuracy (%)**")
            if len(data["rolling_series"]) >= 2:
                st.line_chart(data["rolling_series"], x="Attempt", y="Rolling 10 Accuracy (%)", height=220)
            else:
                st.caption("Answer at least 2 questions to plot rolling accuracy.")
        with ch2:
            st.markdown("**14-Day Study Activity**")
            if any(d["Answered"] > 0 for d in data["daily_activity"]):
                st.bar_chart(data["daily_activity"], x="Date", y=["Answered", "Correct"], height=220)
            else:
                st.caption("No timestamped answers in the last 14 days.")

    # Practice Exam Trend
    if data["scoped_exams"]:
        st.subheader("Practice Exam Progression")
        exam_pts = [
            {"Attempt": idx, "Score (%)": h.get("pct", 0)}
            for idx, h in enumerate(reversed(data["scoped_exams"]), start=1)
        ]
        if len(exam_pts) >= 2:
            st.line_chart(exam_pts, x="Attempt", y="Score (%)", height=200)
        latest_exam = data["scoped_exams"][0]
        st.caption(
            f"Latest mock exam: **{latest_exam.get('pct', 0)}%** "
            f"({latest_exam.get('correct', 0)}/{latest_exam.get('total', 0)}) · "
            f"{len(data['scoped_exams'])} total attempt(s)"
        )

    # Weakest Topics / Tags
    if data["weak_tags"]:
        st.subheader("Weakest Topics (by Tag)")
        for idx_t, t in enumerate(data["weak_tags"]):
            t_col, btn_col = st.columns([4.5, 1])
            t_col.progress(
                t["correct"] / t["answered"],
                text=f"`{t['tag']}` — {t['accuracy_pct']:.0f}% ({t['correct']}/{t['answered']} · {t['wrong']} wrong)",
            )
            if btn_col.button("Drill", key=f"an_tag_{idx_t}", width="stretch"):
                st.session_state["fc_search_query"] = t["tag"]
                st.session_state["flashcard_status_filter"] = "All"
                st.session_state["fc_domain_filter"] = "All domains"
                st.session_state["navbar_selection"] = "Flashcards"
                st.session_state.active_page = "Flashcards"
                st.rerun()

    # Export & Restore study data
    with st.expander("💾 Export & Restore Your Browser Study Data", expanded=False):
        b1, b2 = st.columns(2)
        b1.download_button(
            "Download study_state.json",
            data=json.dumps(study_state, ensure_ascii=False, indent=2),
            file_name="study_state_backup.json",
            mime="application/json",
            icon=":material/download:",
            width="stretch",
        )
        b2.download_button(
            "Download explanations.json",
            data=json.dumps(explanations, ensure_ascii=False, indent=2),
            file_name="explanations_backup.json",
            mime="application/json",
            icon=":material/download:",
            width="stretch",
        )
        uploaded = st.file_uploader("Restore progress from study_state_backup.json", type=["json"], key="restore_study_backup")
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            sig = f"{uploaded.name}:{len(raw_bytes)}:{hash(raw_bytes)}"
            if st.session_state.get("_last_restored_sig") != sig:
                try:
                    parsed_backup = json.loads(raw_bytes.decode("utf-8"))
                    if not isinstance(parsed_backup, dict):
                        raise ValueError("Backup JSON must be an object.")
                    restored = storage.normalize_study_state(parsed_backup)
                    st.session_state.study_state = restored
                    st.session_state["study_state_dirty"] = True
                    st.session_state["study_state_hydrated"] = True
                    st.session_state["_last_restored_sig"] = sig
                    st.session_state.pop("_study_state_json_cache", None)
                    st.session_state.pop("state_key", None)
                    _bump_version("_study_ver")
                    st.success("Restored study data to this browser's localStorage.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not import backup JSON: {e}")


# ------------------------------------------------
# App Initialization & Sidebar
# ------------------------------------------------

@st.cache_resource
def _get_study_state_storage_component():
    return st.components.v2.component(
        "study_state_local_storage",
        css=":host { display: none; }",
        js="""
export default function(component) {
  const { data, setStateValue } = component;
  const key = (data && data.key) || 'cert_flashcards_study_state_v1';
  if (data && data.need_read) {
    let raw = '{}';
    try {
      raw = window.localStorage.getItem(key) || '{}';
    } catch (e) {}
    setStateValue('state', raw);
    return;
  }
  if (data && typeof data.write === 'string') {
    try {
      if (window.localStorage.getItem(key) !== data.write) {
        window.localStorage.setItem(key, data.write);
      }
    } catch (e) {
      try {
        const parsed = JSON.parse(data.write);
        if (parsed && Array.isArray(parsed.attempt_log)) {
          parsed.attempt_log = parsed.attempt_log.slice(-500);
          window.localStorage.setItem(key, JSON.stringify(parsed));
        }
      } catch (e2) {}
    }
  }
}
""",
    )


def _flush_background_cloud_sync() -> None:
    """Wait briefly for any in-flight Supabase user-file upload before manual Save/Load."""
    cloud_state = st.session_state.get("bg_cloud_sync_state")
    if cloud_state is None:
        return
    with cloud_state["lock"]:
        thread = cloud_state.get("thread")
    if thread is not None and thread.is_alive():
        thread.join(timeout=10)
    with cloud_state["lock"]:
        if cloud_state.get("error"):
            st.session_state.storage_error = cloud_state["error"]
            cloud_state["error"] = None


def _get_validated_cloud_user_id() -> tuple[str, str | None]:
    raw = str(st.session_state.get("cloud_user_id_input") or "")
    try:
        return storage.normalize_user_id(raw), None
    except ValueError as e:
        return "", str(e)


def _start_background_cloud_user_save(user_id: str, study_state: dict, serialized_json: str) -> None:
    """Upload the user's study_state JSON file to Supabase Storage asynchronously, coalescing rapid updates."""
    cloud_state = st.session_state.get("bg_cloud_sync_state")
    if cloud_state is None:
        cloud_state = {
            "lock": threading.Lock(),
            "running": False,
            "pending": None,
            "thread": None,
            "error": None,
            "last_saved_notice": None,
        }
        st.session_state["bg_cloud_sync_state"] = cloud_state

    snapshot = copy.deepcopy(study_state)
    with cloud_state["lock"]:
        cloud_state["pending"] = (user_id, snapshot)
        if cloud_state["running"]:
            st.session_state["_cloud_synced_payload"] = serialized_json
            return
        cloud_state["running"] = True

    def _worker() -> None:
        while True:
            with cloud_state["lock"]:
                item = cloud_state["pending"]
                cloud_state["pending"] = None
                if item is None:
                    cloud_state["running"] = False
                    return
            target_uid, target_state = item
            try:
                storage.save_user_study_state(target_uid, target_state)
                with cloud_state["lock"]:
                    cloud_state["error"] = None
                    cloud_state["last_saved_notice"] = f"users/{target_uid}.json"
            except Exception as exc:
                with cloud_state["lock"]:
                    cloud_state["error"] = str(exc)

    thread = threading.Thread(target=_worker, daemon=True)
    with cloud_state["lock"]:
        cloud_state["thread"] = thread
    st.session_state["_cloud_synced_payload"] = serialized_json
    thread.start()


def _maybe_auto_sync_cloud_user(study_state: dict, serialized_json: str | None) -> None:
    """Auto-upload mutations to Supabase Storage when a valid User ID is armed and configured."""
    if not serialized_json or not storage.is_configured():
        return
    if not st.session_state.get("study_state_dirty"):
        return
    uid, err = _get_validated_cloud_user_id()
    if err or not uid:
        return
    if st.session_state.get("cloud_sync_armed_uid") != uid:
        return
    if st.session_state.get("_cloud_synced_payload") == serialized_json:
        return
    _start_background_cloud_user_save(uid, study_state, serialized_json)


def _render_cloud_sync_section(study_state: dict, questions_by_id: dict[str, dict]) -> None:
    """Render sidebar User ID controls to save/load per-user study data as a Supabase Storage JSON file."""
    _, uid_err = _get_validated_cloud_user_id()
    notice = st.session_state.get("cloud_sync_notice")
    expanded = bool(notice or uid_err or st.session_state.get("_cloud_sync_expanded"))

    with st.expander("☁️ Cloud Sync (User ID)", expanded=expanded):
        st.caption("Optional: enter a unique User ID to save and load your progress from a file in Supabase Storage (`users/<id>.json`).")
        st.text_input(
            "User ID",
            placeholder="e.g. mishal_01",
            key="cloud_user_id_input",
            help="3–64 characters: letters, numbers, '-' or '_'. Explanations remain shared across all users.",
        )
        uid, uid_err = _get_validated_cloud_user_id()
        configured = storage.is_configured()
        if not configured:
            st.caption("Supabase Storage is not configured in this environment.")
        elif uid_err:
            st.warning(uid_err)
        elif uid:
            if st.session_state.get("cloud_sync_armed_uid") == uid:
                last_file = st.session_state.get("cloud_last_saved") or f"users/{uid}.json"
                st.caption(f"Auto-sync active → `{last_file}`")
            else:
                st.caption(f"File: `users/{uid}.json` — click **Load** to restore or **Save** to upload & enable auto-sync.")

        b_save, b_load = st.columns(2)
        disabled = (not configured) or (not uid) or bool(uid_err)
        if b_save.button("Save", icon=":material/cloud_upload:", key="cloud_sync_save", disabled=disabled, width="stretch"):
            _flush_background_saves()
            _flush_background_cloud_sync()
            try:
                latest_state = get_study_state()
                saved = storage.save_user_study_state(uid, latest_state)
                st.session_state["cloud_sync_armed_uid"] = uid
                st.session_state["_cloud_synced_payload"] = storage.build_study_state_json(saved)
                st.session_state["cloud_last_saved"] = f"users/{uid}.json"
                st.session_state["cloud_sync_notice"] = (
                    "success",
                    f"Saved {len(saved.get('attempts') or {})} answered question(s) to `users/{uid}.json`.",
                )
                st.session_state["_cloud_sync_expanded"] = True
                st.session_state.pop("storage_error", None)
                st.rerun()
            except Exception as exc:
                st.session_state["cloud_sync_notice"] = ("error", f"Cloud save failed: {exc}")
                st.session_state["_cloud_sync_expanded"] = True
                st.rerun()

        if b_load.button("Load", icon=":material/cloud_download:", key="cloud_sync_load", disabled=disabled, width="stretch"):
            _flush_background_saves()
            _flush_background_cloud_sync()
            try:
                loaded_state, found = storage.load_user_study_state(uid)
                if not found:
                    st.session_state["cloud_sync_notice"] = (
                        "info",
                        f"No saved file found for `{uid}` yet. Click **Save** to upload your current progress.",
                    )
                    st.session_state["_cloud_sync_expanded"] = True
                    st.rerun()
                else:
                    if questions_by_id:
                        storage.apply_answer_overrides_to_questions(
                            list(questions_by_id.values()),
                            loaded_state.get("answer_overrides"),
                        )
                        loaded_state, _ = storage.sync_exam_answers_to_attempts(loaded_state, questions_by_id)
                    st.session_state["study_state"] = loaded_state
                    st.session_state["study_state_hydrated"] = True
                    st.session_state["study_state_dirty"] = False
                    st.session_state["cloud_sync_armed_uid"] = uid
                    st.session_state["_cloud_synced_payload"] = storage.build_study_state_json(loaded_state)
                    st.session_state["cloud_last_saved"] = f"users/{uid}.json"
                    st.session_state.pop("_study_state_json_cache", None)
                    st.session_state.pop("state_key", None)
                    st.session_state.pop("storage_error", None)
                    _bump_version("_study_ver")
                    st.session_state["cloud_sync_notice"] = (
                        "success",
                        f"Loaded {len(loaded_state.get('attempts') or {})} answered question(s) from `users/{uid}.json`.",
                    )
                    st.session_state["_cloud_sync_expanded"] = True
                    st.rerun()
            except Exception as exc:
                st.session_state["cloud_sync_notice"] = ("error", f"Cloud load failed: {exc}")
                st.session_state["_cloud_sync_expanded"] = True
                st.rerun()

        active_notice = st.session_state.pop("cloud_sync_notice", None)
        if active_notice:
            level, msg = active_notice
            if level == "success":
                st.success(msg)
            elif level == "info":
                st.info(msg)
            else:
                st.error(msg)


def _sync_study_state_with_local_storage(questions_by_id: dict[str, dict] | None = None) -> dict:
    """Hydrate per-user study state from browser localStorage on initial load and persist changes."""
    if "study_state" not in st.session_state:
        st.session_state.study_state = storage.default_study_state()
        _bump_version("_study_ver")

    if st.session_state.get("study_state_dirty"):
        st.session_state["study_state_hydrated"] = True

    hydrated = bool(st.session_state.get("study_state_hydrated", False))
    if hydrated and questions_by_id:
        storage.apply_answer_overrides_to_questions(
            list(questions_by_id.values()),
            (st.session_state.study_state or {}).get("answer_overrides"),
        )
        synced_state, sync_changed = storage.sync_exam_answers_to_attempts(st.session_state.study_state, questions_by_id)
        if sync_changed:
            st.session_state["study_state"] = synced_state
            st.session_state["study_state_dirty"] = True
            st.session_state.pop("state_key", None)
            st.session_state.pop("_study_state_json_cache", None)
            _bump_version("_study_ver")

    write_payload = None
    if hydrated:
        ver = int(st.session_state.get("_study_ver", 0))
        cached = st.session_state.get("_study_state_json_cache")
        if cached is not None and cached[0] == ver:
            write_payload = cached[1]
        else:
            write_payload = storage.build_study_state_json(st.session_state.study_state)
            st.session_state["_study_state_json_cache"] = (ver, write_payload)
        _maybe_auto_sync_cloud_user(st.session_state.study_state, write_payload)

    comp = _get_study_state_storage_component()
    res = comp(
        key="study_state_local_bridge",
        data={
            "key": storage.STUDY_STATE_STORAGE_KEY,
            "need_read": not hydrated,
            "write": write_payload,
        },
        on_state_change=lambda: None,
    )
    raw_state = getattr(res, "state", None)
    if not hydrated and raw_state is not None:
        st.session_state["study_state_hydrated"] = True
        parsed_state = storage.parse_study_state_json(raw_state)
        if questions_by_id:
            storage.apply_answer_overrides_to_questions(
                list(questions_by_id.values()),
                parsed_state.get("answer_overrides"),
            )
            parsed_state, sync_changed = storage.sync_exam_answers_to_attempts(parsed_state, questions_by_id)
            if sync_changed:
                st.session_state["study_state_dirty"] = True
        if parsed_state != st.session_state.study_state:
            st.session_state["study_state"] = parsed_state
            st.session_state.pop("state_key", None)
            st.session_state.pop("_study_state_json_cache", None)
            _bump_version("_study_ver")
            st.rerun()
    return st.session_state.study_state

@st.cache_resource
def _get_sidebar_storage_component():
    return st.components.v2.component(
        "sidebar_local_storage",
        css=":host { display: none; }",
        js="""
export default function(component) {
  const { data, setStateValue } = component;
  const key = (data && data.key) || 'cert_flashcards_sidebar_prefs_v1';
  if (data && data.need_read) {
    let raw = '{}';
    try {
      raw = window.localStorage.getItem(key) || '{}';
    } catch (e) {}
    setStateValue('prefs', raw);
    return;
  }
  if (data && typeof data.write === 'string') {
    try {
      if (window.localStorage.getItem(key) !== data.write) {
        window.localStorage.setItem(key, data.write);
      }
    } catch (e) {}
  }
}
""",
    )


def _build_flashcards_state_key() -> tuple:
    return (
        str(st.session_state.get("shuffle_seed_widget", "")).strip(),
        tuple(st.session_state.get("selected_sections_widget") or ()),
        str(st.session_state.get("flashcard_status_filter", "All")),
        str(st.session_state.get("fc_domain_filter") or "All domains"),
        str(st.session_state.get("fc_study_order") or storage.VALID_STUDY_ORDERS[0]),
        str(st.session_state.get("fc_search_query") or "").strip().lower(),
    )


def _sync_sidebar_prefs_with_local_storage(sections: list[str]) -> None:
    """Hydrate sidebar settings from browser localStorage on initial load and persist edits."""
    default_sections = sections[:1]
    if "_prefs_defaults" not in st.session_state:
        st.session_state["_prefs_defaults"] = (list(default_sections), "", "All")
    if "selected_sections_widget" not in st.session_state:
        st.session_state["selected_sections_widget"] = list(default_sections)
    if "shuffle_seed_widget" not in st.session_state:
        st.session_state["shuffle_seed_widget"] = ""
    if "flashcard_status_filter" not in st.session_state:
        st.session_state["flashcard_status_filter"] = "All"
    if "fc_domain_filter" not in st.session_state:
        st.session_state["fc_domain_filter"] = "All domains"
    if "fc_study_order" not in st.session_state:
        st.session_state["fc_study_order"] = storage.VALID_STUDY_ORDERS[0]
    if "fc_search_query" not in st.session_state:
        st.session_state["fc_search_query"] = ""
    if "cloud_user_id_input" not in st.session_state:
        st.session_state["cloud_user_id_input"] = ""

    current_tuple = (
        list(st.session_state["selected_sections_widget"]),
        str(st.session_state["shuffle_seed_widget"]),
        str(st.session_state["flashcard_status_filter"]),
    )
    if not st.session_state.get("prefs_hydrated") and current_tuple != st.session_state["_prefs_defaults"]:
        st.session_state["prefs_hydrated"] = True

    hydrated = bool(st.session_state.get("prefs_hydrated", False))
    upcoming_state_key = _build_flashcards_state_key()
    will_reset_index = (
        st.session_state.get("state_key") is not None
        and st.session_state.get("state_key") != upcoming_state_key
        and not st.session_state.get("pending_restore_question_number")
    )
    effective_qnum = 1 if will_reset_index else (st.session_state.get("index", 0) + 1)
    saved_uid, _ = _get_validated_cloud_user_id()
    write_payload = (
        storage.build_sidebar_prefs(
            st.session_state["selected_sections_widget"],
            st.session_state["shuffle_seed_widget"],
            st.session_state["flashcard_status_filter"],
            question_number=effective_qnum,
            study_order=st.session_state.get("fc_study_order"),
            user_id=saved_uid,
        )
        if hydrated
        else None
    )
    comp = _get_sidebar_storage_component()
    res = comp(
        key="sidebar_prefs_bridge",
        data={
            "key": storage.SIDEBAR_PREFS_STORAGE_KEY,
            "need_read": not hydrated,
            "write": write_payload,
        },
        on_prefs_change=lambda: None,
    )
    raw_prefs = getattr(res, "prefs", None)
    if not hydrated and raw_prefs is not None:
        st.session_state["prefs_hydrated"] = True
        parsed = storage.parse_sidebar_prefs(raw_prefs, sections)
        changed = False
        if "selected_sections" in parsed and parsed["selected_sections"] != st.session_state.get("selected_sections_widget"):
            st.session_state["selected_sections_widget"] = parsed["selected_sections"]
            changed = True
        if "seed" in parsed and parsed["seed"] != st.session_state.get("shuffle_seed_widget"):
            st.session_state["shuffle_seed_widget"] = parsed["seed"]
            changed = True
        if "status_filter" in parsed and parsed["status_filter"] != st.session_state.get("flashcard_status_filter"):
            st.session_state["flashcard_status_filter"] = parsed["status_filter"]
            changed = True
        if "study_order" in parsed and parsed["study_order"] != st.session_state.get("fc_study_order"):
            st.session_state["fc_study_order"] = parsed["study_order"]
            changed = True
        if "user_id" in parsed and parsed["user_id"] != st.session_state.get("cloud_user_id_input"):
            st.session_state["cloud_user_id_input"] = parsed["user_id"]
            st.session_state["cloud_sync_armed_uid"] = parsed["user_id"]
            changed = True
        if "question_number" in parsed and parsed["question_number"] > 1:
            st.session_state["pending_restore_question_number"] = parsed["question_number"]
            st.session_state["index"] = parsed["question_number"] - 1
            changed = True
        if changed:
            st.rerun()


questions = load_questions()
if not questions:
    st.error("No question files found in `data/`.")
    st.stop()
questions_by_id = {q["question_id"]: q for q in questions}

explanations = get_explanations()
if _commit_completed_background_jobs(questions):
    explanations = st.session_state.explanations
    storage.apply_answer_overrides_to_questions(
        [*(questions or []), *(st.session_state.get("order") or [])],
        get_study_state().get("answer_overrides"),
    )

with st.sidebar:
    st.title("🧠 Cert Flashcards")
    sections = sorted({q["section_name"] for q in questions})
    _sync_sidebar_prefs_with_local_storage(sections)
    _sync_study_state_with_local_storage(questions_by_id)
    selected_sections = st.multiselect(
        "Exam",
        sections,
        placeholder="Choose an exam",
        key="selected_sections_widget",
    )
    seed = st.text_input(
        "Shuffle seed",
        help="The same seed gives the same question order. Leave blank for random.",
        key="shuffle_seed_widget",
    ).strip()
    status_filter = st.selectbox(
        "Card status filter",
        list(storage.VALID_STATUS_FILTERS),
        key="flashcard_status_filter",
    )

study_state = get_study_state()
storage.apply_answer_overrides_to_questions(questions, study_state.get("answer_overrides"))
attempts = study_state.get("attempts") or {}
attempt_log = study_state.get("attempt_log") or []
cheat_cards = study_state.get("cheat_sheets") or []

# ------------------------------------------------
# Top Navbar
# ------------------------------------------------
nav_options = ["Flashcards", "Practice Exam", "Analytics", "Cheat Sheets", "Explanations"]
if not st.session_state.get("navbar_selection"):
    st.session_state["navbar_selection"] = st.session_state.get("active_page", "Flashcards")
selected_nav = st.segmented_control(
    "Navigation",
    options=nav_options,
    format_func=lambda opt: (
        ":material/style: Flashcards"
        if opt == "Flashcards"
        else ":material/timer: Practice Exam"
        if opt == "Practice Exam"
        else ":material/insights: Analytics"
        if opt == "Analytics"
        else f":material/bolt: Cheat Sheets ({len(cheat_cards)})"
        if opt == "Cheat Sheets"
        else f":material/auto_stories: Explanations ({len(explanations)})"
    ),
    label_visibility="collapsed",
    width="stretch",
    key="navbar_selection",
)
active_page = selected_nav or st.session_state.get("active_page", "Flashcards")
st.session_state.active_page = active_page

if st.session_state.get("storage_error"):
    st.warning(f"Supabase Storage sync issue: {st.session_state.storage_error}")

def _render_storage_footer(attempts: dict, cheat_cards: list, explanations: dict) -> None:
    uid, uid_err = _get_validated_cloud_user_id()
    cloud_tag = (
        f" · ☁️ user: `{uid}`"
        if storage.is_configured() and uid and not uid_err and st.session_state.get("cloud_sync_armed_uid") == uid
        else ""
    )
    if storage.is_configured():
        st.caption(
            f"💾 Browser local{cloud_tag} · {len(attempts)} answered · {len(cheat_cards)} cheat cards · "
            f"☁️ {len(explanations)} shared explanations"
        )
    else:
        st.caption(f"💾 Browser local · {len(attempts)} answered · {len(cheat_cards)} cheat cards")


if active_page != "Flashcards":
    with st.sidebar:
        st.divider()
        _render_cloud_sync_section(study_state, questions_by_id)
        _render_storage_footer(attempts, cheat_cards, explanations)

if active_page == "Explanations":
    render_explanations_page(questions, selected_sections, explanations)
    st.stop()

if active_page == "Cheat Sheets":
    render_cheat_sheets_page(questions, selected_sections, study_state)
    st.stop()

if active_page == "Analytics":
    render_analytics_page(questions, selected_sections, study_state, explanations)
    st.stop()

if active_page == "Practice Exam":
    render_practice_exam_page(questions, selected_sections, study_state, explanations)
    st.stop()

if not selected_sections:
    st.info("👈 Choose an exam in the sidebar to start.")
    st.stop()

bookmarks_set = set(study_state.get("bookmarks") or [])
notes_map = study_state.get("notes") or {}
srs_map = study_state.get("srs") or {}
due_qids_set = storage.get_srs_due_qids(study_state)

section_pool = [q for q in questions if q["section_name"] in selected_sections]
domain_choices = ["All domains"]
if len(selected_sections) == 1 and selected_sections[0] in practice_exam.EXAM_DOMAINS:
    domain_choices.extend(label for _, label, _ in practice_exam.EXAM_DOMAINS[selected_sections[0]])
if any(q["prompt"].startswith("Case Study:") for q in section_pool):
    domain_choices.append("Case Studies")
if st.session_state.get("fc_domain_filter") not in domain_choices:
    st.session_state["fc_domain_filter"] = "All domains"

fc_f1, fc_f2, fc_f3 = st.columns([2, 1.7, 1.5])
search_query = fc_f1.text_input(
    "Search cards",
    placeholder="Search keyword, tag, or ID (e.g. Vertex, vnet, az104-0012)...",
    label_visibility="collapsed",
    key="fc_search_query",
).strip().lower()
domain_filter = fc_f2.selectbox(
    "Domain filter",
    domain_choices,
    label_visibility="collapsed",
    key="fc_domain_filter",
)
study_order = fc_f3.selectbox(
    "Study order",
    list(storage.VALID_STUDY_ORDERS),
    label_visibility="collapsed",
    key="fc_study_order",
)

# Rebuild card order only when exam selection, seed, filters, search, or order changes
state_key = _build_flashcards_state_key()
pending_jump_qid = st.session_state.pop("pending_jump_qid", None)
if st.session_state.get("state_key") != state_key:
    pool = list(section_pool)
    if status_filter == "Unanswered":
        pool = [q for q in pool if q["question_id"] not in attempts]
    elif status_filter == "Wrong":
        pool = [q for q in pool if q["question_id"] in attempts and not attempts[q["question_id"]].get("correct")]
    elif status_filter == "Due for Review":
        pool = [q for q in pool if q["question_id"] in due_qids_set]
    elif status_filter == "Bookmarked":
        pool = [q for q in pool if q["question_id"] in bookmarks_set]

    if domain_filter == "Case Studies":
        pool = [q for q in pool if q["prompt"].startswith("Case Study:")]
    elif domain_filter != "All domains":
        pool = [q for q in pool if practice_exam.question_domain_label(q) == domain_filter]

    if search_query:
        pool = [
            q for q in pool
            if search_query in q["question_id"].lower()
            or search_query in q["prompt"].lower()
            or any(search_query in str(t).lower() for t in (q.get("tags") or []))
            or any(search_query in str(a.get("text") or "").lower() for a in q["answers"])
            or search_query in str(notes_map.get(q["question_id"], "")).lower()
        ]

    rng = random.Random(seed or None)
    rng.shuffle(pool)
    if study_order == storage.VALID_STUDY_ORDERS[1]:
        def _smart_rank(item: dict) -> tuple[int, str]:
            q_id = item["question_id"]
            att = attempts.get(q_id)
            if q_id in due_qids_set and att and not att.get("correct"):
                tier = 0
            elif q_id in due_qids_set:
                tier = 1
            elif att is None:
                tier = 2
            elif q_id in bookmarks_set:
                tier = 3
            else:
                tier = 4
            due_iso = str((srs_map.get(q_id) or {}).get("due_at") or "")
            return (tier, due_iso)

        pool.sort(key=_smart_rank)

    restored_qnum = st.session_state.pop("pending_restore_question_number", None)
    start_index = min(max(0, restored_qnum - 1), len(pool) - 1) if (restored_qnum and pool) else 0
    st.session_state.update(state_key=state_key, order=pool, index=start_index)

order = st.session_state.order
if pending_jump_qid:
    for j_idx, item in enumerate(order):
        if item["question_id"] == pending_jump_qid:
            st.session_state.index = j_idx
            break

total = len(order)
if total == 0:
    with st.sidebar:
        st.divider()
        _render_cloud_sync_section(study_state, questions_by_id)
        _render_storage_footer(attempts, cheat_cards, explanations)
    st.info(f"No questions match '{status_filter}'" + (f" / '{domain_filter}'" if domain_filter != "All domains" else "") + (f" / '{search_query}'" if search_query else "") + ". Adjust filters above or in the sidebar.")
    st.stop()

i = min(st.session_state.index, total - 1)
st.session_state.index = i

# Scoped performance metrics from persisted attempts (memoized)
section_qids = {q["question_id"] for q in section_pool}
scoped_attempts = {qid: rec for qid, rec in attempts.items() if qid in section_qids}

with st.sidebar:
    jump = st.number_input("Go to question", min_value=1, max_value=total, value=i + 1, step=1)
    if st.button("Go", width="stretch"):
        st.session_state.index = jump - 1
        st.rerun()

    st.divider()
    st.subheader("📊 Performance")
    sidebar_metrics = _get_cached_analytics(questions, study_state, explanations, selected_sections)
    c1, c2 = st.columns(2)
    c1.metric("Overall", f"{sidebar_metrics['overall_pct']:.0f}%" if sidebar_metrics["overall_pct"] is not None else "0%")
    c2.metric("Last 10", f"{sidebar_metrics['last_10_pct']:.0f}%" if sidebar_metrics["last_10_pct"] is not None else "0%")
    c3, c4 = st.columns(2)
    c3.metric(
        "Readiness",
        f"{sidebar_metrics['readiness_pct']:.0f}%" if sidebar_metrics["readiness_pct"] is not None else "—",
        f"{sidebar_metrics['readiness_delta']:+.0f}%" if sidebar_metrics["readiness_delta"] is not None else None,
    )
    c4.metric(
        "Streak",
        f"{sidebar_metrics['current_streak']}",
        f"Due: {sidebar_metrics['due_count']} · Wrong: {sidebar_metrics['wrong_count']}",
    )
    st.caption(
        f"{sidebar_metrics['answered_count']} of {sidebar_metrics['total_questions']} answered "
        f"({sidebar_metrics['coverage_pct']:.0f}%) · {sidebar_metrics['bookmarked_count']} saved"
    )

    if scoped_attempts or attempts:
        if st.button("Restart progress to 0", icon=":material/restart_alt:", key="reset_ask", width="stretch"):
            st.session_state.confirm_reset_progress = True

    if st.session_state.get("confirm_reset_progress"):
        st.warning("Reset answered progress back to 0?")
        r1, r2 = st.columns(2)
        if r1.button("Selected exam(s)", type="primary", key="reset_sel_yes", width="stretch"):
            _flush_background_saves(None)
            _mutate_study_state(storage.reset_progress, selected_sections)
            st.session_state.confirm_reset_progress = False
            st.session_state.revealed_qids = set()
            st.session_state.flashcard_reset_seq = st.session_state.get("flashcard_reset_seq", 0) + 1
            st.session_state.index = 0
            st.rerun()
        if r2.button("All exams", key="reset_all_yes", width="stretch"):
            _flush_background_saves(None)
            _mutate_study_state(storage.reset_progress, None)
            st.session_state.confirm_reset_progress = False
            st.session_state.revealed_qids = set()
            st.session_state.flashcard_reset_seq = st.session_state.get("flashcard_reset_seq", 0) + 1
            st.session_state.index = 0
            st.rerun()
        if st.button("Cancel", key="reset_cancel", width="stretch"):
            st.session_state.confirm_reset_progress = False
            st.rerun()

    st.divider()
    _render_cloud_sync_section(study_state, questions_by_id)
    _render_storage_footer(attempts, cheat_cards, explanations)

# ------------------------------------------------
# Flashcard Question Client Bridge (5s Answer Cache + Instant Check + Shortcuts)
# ------------------------------------------------

@st.cache_resource
def _get_flashcard_question_component():
    return st.components.v2.component(
        "flashcard_question_bridge",
        html='<div id="fc-root"></div>',
        css="""
:host {
  display: block;
  font-family: inherit;
  color: inherit;
}
#fc-root {
  font-family: inherit;
  color: inherit;
  font-size: 0.95rem;
  line-height: 1.5;
}
.fc-options {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.fc-option {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 10px 12px;
  border-radius: 8px;
  border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
  cursor: pointer;
  transition: background-color 0.12s ease, border-color 0.12s ease;
  user-select: text;
}
.fc-option:hover {
  background-color: color-mix(in srgb, currentColor 5%, transparent);
}
.fc-option.selected {
  border-color: var(--st-primary-color, #6366F1);
  background-color: color-mix(in srgb, var(--st-primary-color, #6366F1) 10%, transparent);
}
.fc-option input {
  margin: 3px 0 0 0;
  accent-color: var(--st-primary-color, #6366F1);
  flex-shrink: 0;
  width: 16px;
  height: 16px;
  cursor: pointer;
}
.fc-keycap {
  font-size: 0.72rem;
  font-weight: 600;
  line-height: 1;
  padding: 3px 6px;
  margin-top: 2px;
  border-radius: 4px;
  border: 1px solid color-mix(in srgb, currentColor 20%, transparent);
  opacity: 0.55;
  flex-shrink: 0;
  font-variant-numeric: tabular-nums;
}
.fc-option.selected .fc-keycap {
  border-color: var(--st-primary-color, #6366F1);
  color: var(--st-primary-color, #6366F1);
  opacity: 0.95;
}
.fc-option-text {
  flex: 1;
  min-width: 0;
  word-break: break-word;
}
.fc-option-text code, .fc-res-text code, .fc-expl code {
  background: color-mix(in srgb, currentColor 10%, transparent);
  padding: 1px 5px;
  border-radius: 4px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.88em;
}
.fc-actions {
  display: grid;
  grid-template-columns: 2fr 1fr;
  gap: 12px;
  margin-top: 14px;
}
.fc-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  border-radius: 8px;
  padding: 8px 14px;
  font-size: 0.92rem;
  font-family: inherit;
  cursor: pointer;
  min-height: 38px;
  transition: opacity 0.12s ease, background-color 0.12s ease;
}
.fc-btn-primary {
  background-color: var(--st-primary-color, #6366F1);
  color: #ffffff;
  border: 1px solid var(--st-primary-color, #6366F1);
  font-weight: 600;
}
.fc-btn-primary:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
.fc-btn-secondary {
  background-color: transparent;
  color: inherit;
  border: 1px solid color-mix(in srgb, currentColor 22%, transparent);
  font-weight: 500;
}
.fc-btn-secondary:hover:not(:disabled) {
  background-color: color-mix(in srgb, currentColor 6%, transparent);
}
.fc-shortcuts {
  font-size: 0.76rem;
  opacity: 0.55;
  margin-top: 8px;
  text-align: right;
}
.fc-alert {
  padding: 12px 14px;
  border-radius: 8px;
  margin-bottom: 12px;
  font-size: 0.95rem;
}
.fc-alert-success {
  background: rgba(33, 195, 84, 0.14);
  border: 1px solid rgba(33, 195, 84, 0.35);
}
.fc-alert-error {
  background: rgba(255, 75, 75, 0.14);
  border: 1px solid rgba(255, 75, 75, 0.35);
}
.fc-alert-info {
  background: rgba(28, 131, 225, 0.14);
  border: 1px solid rgba(28, 131, 225, 0.35);
}
.fc-res-item {
  margin-bottom: 10px;
}
.fc-res-line {
  display: flex;
  align-items: flex-start;
  gap: 8px;
}
.fc-icon {
  font-weight: 700;
  flex-shrink: 0;
  width: 18px;
  text-align: center;
}
.fc-icon-ok { color: #21c354; }
.fc-icon-bad { color: #ff4b4b; }
.fc-icon-idle { opacity: 0.5; }
.fc-expl {
  font-size: 0.85em;
  opacity: 0.78;
  margin: 2px 0 0 26px;
}
.fc-sub-note {
  font-size: 0.82rem;
  opacity: 0.7;
  margin-top: 10px;
}
""",
        js="""
export default function(component) {
  const { data, parentElement, setTriggerValue } = component;
  const root = parentElement.getElementById('fc-root');
  if (!root || !data || !data.qid) {
    return;
  }

  const qid = data.qid;
  const multi = Boolean(data.multi);
  const options = Array.isArray(data.options) ? data.options : [];
  const cacheKey = data.cache_key || 'cert_flashcards_answer_cache_v1';
  const cacheVersion = data.cache_version || 'v1';
  const dwellMs = Number.isFinite(data.dwell_ms) ? Number(data.dwell_ms) : 5000;
  const resetSeq = Number(data.reset_seq || 0);
  const canPrev = Boolean(data.can_prev);
  const canNext = Boolean(data.can_next);
  const maxCacheEntries = 300;

  if (!window.__certFlashcardUi) {
    window.__certFlashcardUi = {
      activeQid: null,
      resetSeq: -1,
      dwellStartedAt: 0,
      prefetchSentForQid: null,
      selected: [],
      localResult: null,
      submitting: false,
      timerId: null,
    };
  }
  const ui = window.__certFlashcardUi;

  if (ui.timerId !== null) {
    clearTimeout(ui.timerId);
    ui.timerId = null;
  }

  if (ui.activeQid !== qid || ui.resetSeq !== resetSeq) {
    ui.activeQid = qid;
    ui.resetSeq = resetSeq;
    ui.dwellStartedAt = Date.now();
    ui.prefetchSentForQid = null;
    ui.selected = [];
    ui.localResult = null;
    ui.submitting = false;
  }

  function readCacheMap() {
    try {
      const raw = window.localStorage.getItem(cacheKey);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === 'object' ? parsed : {};
    } catch (e) {
      return {};
    }
  }

  function writeCacheMap(map) {
    try {
      const keys = Object.keys(map);
      if (keys.length > maxCacheEntries) {
        keys.sort((a, b) => ((map[a] && map[a].cached_at) || 0) - ((map[b] && map[b].cached_at) || 0));
        for (let idx = 0; idx < keys.length - maxCacheEntries; idx += 1) {
          delete map[keys[idx]];
        }
      }
      window.localStorage.setItem(cacheKey, JSON.stringify(map));
    } catch (e) {}
  }

  function getCachedAnswer(targetQid) {
    if (data.answer_payload && data.answer_payload.qid === targetQid) {
      return data.answer_payload;
    }
    const map = readCacheMap();
    const entry = map[targetQid];
    if (!entry) return null;
    if (entry.version !== cacheVersion) {
      delete map[targetQid];
      writeCacheMap(map);
      return null;
    }
    return entry;
  }

  if (data.answer_payload && data.answer_payload.qid === qid) {
    const map = readCacheMap();
    map[qid] = {
      correct_texts: data.answer_payload.correct_texts || [],
      answers: data.answer_payload.answers || [],
      version: cacheVersion,
      cached_at: Date.now(),
    };
    writeCacheMap(map);
  }

  function appendFormattedText(el, rawText) {
    const text = String(rawText || '');
    const parts = text.split(/(`[^`\\n]+`)/g);
    for (const part of parts) {
      if (!part) continue;
      if (part.startsWith('`') && part.endsWith('`') && part.length >= 2) {
        const code = document.createElement('code');
        code.textContent = part.slice(1, -1);
        el.appendChild(code);
      } else {
        const lines = part.split('\\n');
        lines.forEach((line, idx) => {
          if (idx > 0) el.appendChild(document.createElement('br'));
          el.appendChild(document.createTextNode(line));
        });
      }
    }
  }

  function sameAnswerSet(aList, bList) {
    const aSet = new Set(aList || []);
    const bSet = new Set(bList || []);
    if (aSet.size !== bSet.size) return false;
    for (const item of aSet) {
      if (!bSet.has(item)) return false;
    }
    return true;
  }

  function submitCheck() {
    if (ui.selected.length === 0 || ui.submitting || ui.localResult) return;
    const actionId = `${qid}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const cached = getCachedAnswer(qid);
    if (cached) {
      const ok = sameAnswerSet(ui.selected, cached.correct_texts);
      ui.localResult = {
        type: 'check',
        qid,
        selected: [...ui.selected],
        ok,
        cached,
      };
      render();
      setTriggerValue('action', { id: actionId, type: 'check', qid, selected: [...ui.selected], ok });
    } else {
      ui.submitting = true;
      render();
      setTriggerValue('action', { id: actionId, type: 'check', qid, selected: [...ui.selected] });
    }
  }

  function submitShow() {
    if (ui.submitting || ui.localResult) return;
    const actionId = `${qid}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const cached = getCachedAnswer(qid);
    if (cached) {
      ui.localResult = {
        type: 'show',
        qid,
        selected: [],
        ok: false,
        cached,
      };
      render();
      setTriggerValue('action', { id: actionId, type: 'show', qid });
    } else {
      ui.submitting = true;
      render();
      setTriggerValue('action', { id: actionId, type: 'show', qid });
    }
  }

  function toggleOption(optText, forceChecked = null) {
    if (ui.submitting || ui.localResult) return;
    if (multi) {
      const next = new Set(ui.selected);
      const checked = forceChecked === null ? !next.has(optText) : forceChecked;
      if (checked) next.add(optText);
      else next.delete(optText);
      ui.selected = options.map((o) => o.text).filter((t) => next.has(t));
    } else {
      ui.selected = (forceChecked === false) ? [] : [optText];
    }
    render();
  }

  function render() {
    root.replaceChildren();
    if (ui.localResult && ui.localResult.qid === qid) {
      const res = ui.localResult;
      const alertDiv = document.createElement('div');
      if (res.type === 'check') {
        alertDiv.className = 'fc-alert ' + (res.ok ? 'fc-alert-success' : 'fc-alert-error');
        alertDiv.textContent = res.ok
          ? '✅ Correct!'
          : '❌ Not quite. The correct answer is marked below.';
      } else {
        alertDiv.className = 'fc-alert fc-alert-info';
        alertDiv.textContent = '👀 Answer revealed (not counted in your score).';
      }
      root.appendChild(alertDiv);

      const pickedSet = new Set(res.selected || []);
      const answerByText = new Map((res.cached.answers || []).map((a) => [a.text, a]));
      const ordered = options.map((opt) => answerByText.get(opt.text) || { text: opt.text, isCorrect: false, explanation: '' });

      for (const ans of ordered) {
        const itemDiv = document.createElement('div');
        itemDiv.className = 'fc-res-item';
        const lineDiv = document.createElement('div');
        lineDiv.className = 'fc-res-line';

        const iconSpan = document.createElement('span');
        const wasPicked = pickedSet.has(ans.text);
        if (ans.isCorrect) {
          iconSpan.className = 'fc-icon fc-icon-ok';
          iconSpan.textContent = '✓';
        } else if (wasPicked) {
          iconSpan.className = 'fc-icon fc-icon-bad';
          iconSpan.textContent = '✕';
        } else {
          iconSpan.className = 'fc-icon fc-icon-idle';
          iconSpan.textContent = '○';
        }
        lineDiv.appendChild(iconSpan);

        const txtSpan = document.createElement('span');
        txtSpan.className = 'fc-res-text';
        const bodyHolder = ans.isCorrect ? document.createElement('strong') : txtSpan;
        appendFormattedText(bodyHolder, ans.text);
        if (ans.isCorrect) {
          txtSpan.appendChild(bodyHolder);
        }
        if (wasPicked) {
          txtSpan.appendChild(document.createTextNode(' — '));
          const em = document.createElement('em');
          em.textContent = 'your answer';
          txtSpan.appendChild(em);
        }
        lineDiv.appendChild(txtSpan);
        itemDiv.appendChild(lineDiv);

        if (ans.explanation) {
          const explDiv = document.createElement('div');
          explDiv.className = 'fc-expl';
          appendFormattedText(explDiv, ans.explanation);
          itemDiv.appendChild(explDiv);
        }
        root.appendChild(itemDiv);
      }

      const note = document.createElement('div');
      note.className = 'fc-sub-note';
      note.textContent = res.type === 'check'
        ? (res.ok ? 'Saving progress in the background...' : 'Saving attempt & preparing explanation in the background...')
        : 'Updating card state...';
      root.appendChild(note);
      return;
    }

    const optsWrap = document.createElement('div');
    optsWrap.className = 'fc-options';
    const selectedSet = new Set(ui.selected);

    options.forEach((opt, idx) => {
      const isChecked = selectedSet.has(opt.text);
      const label = document.createElement('label');
      label.className = 'fc-option' + (isChecked ? ' selected' : '');

      const input = document.createElement('input');
      input.type = multi ? 'checkbox' : 'radio';
      input.name = multi ? `fc-cb-${qid}-${idx}` : `fc-radio-${qid}`;
      input.checked = isChecked;
      input.disabled = ui.submitting;
      input.addEventListener('change', () => toggleOption(opt.text, input.checked));

      const keycap = document.createElement('span');
      keycap.className = 'fc-keycap';
      keycap.textContent = String(idx + 1);

      const textSpan = document.createElement('span');
      textSpan.className = 'fc-option-text';
      appendFormattedText(textSpan, opt.text);

      label.appendChild(input);
      if (options.length <= 9) {
        label.appendChild(keycap);
      }
      label.appendChild(textSpan);
      optsWrap.appendChild(label);
    });
    root.appendChild(optsWrap);

    const actionsRow = document.createElement('div');
    actionsRow.className = 'fc-actions';

    const checkBtn = document.createElement('button');
    checkBtn.type = 'button';
    checkBtn.className = 'fc-btn fc-btn-primary';
    checkBtn.disabled = ui.submitting || ui.selected.length === 0;
    checkBtn.textContent = ui.submitting ? 'Checking...' : '✓ Check answer';
    checkBtn.addEventListener('click', submitCheck);

    const showBtn = document.createElement('button');
    showBtn.type = 'button';
    showBtn.className = 'fc-btn fc-btn-secondary';
    showBtn.disabled = ui.submitting;
    showBtn.textContent = '👁 Show answer';
    showBtn.addEventListener('click', submitShow);

    actionsRow.appendChild(checkBtn);
    actionsRow.appendChild(showBtn);
    root.appendChild(actionsRow);

    const hints = document.createElement('div');
    hints.className = 'fc-shortcuts';
    hints.textContent = `1–${Math.min(9, options.length)} select · Enter check · S reveal · N/P nav`;
    root.appendChild(hints);
  }

  function isEditableTarget(el) {
    let cur = el;
    while (cur) {
      if (cur.shadowRoot && cur.shadowRoot.activeElement) {
        cur = cur.shadowRoot.activeElement;
      } else {
        break;
      }
    }
    if (!cur) return false;
    if (cur.isContentEditable) return true;
    const tag = (cur.tagName || '').toUpperCase();
    if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
    if (tag === 'INPUT') {
      const t = (cur.type || 'text').toLowerCase();
      return t !== 'radio' && t !== 'checkbox' && t !== 'button';
    }
    return false;
  }

  function onKeyDown(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (isEditableTarget(e.target) || isEditableTarget(document.activeElement)) return;
    const k = e.key;
    if (k >= '1' && k <= '9') {
      const idx = Number(k) - 1;
      if (idx < options.length && !ui.localResult && !ui.submitting) {
        e.preventDefault();
        toggleOption(options[idx].text);
      }
    } else if (k === 'Enter' && !ui.localResult && !ui.submitting && ui.selected.length > 0) {
      e.preventDefault();
      submitCheck();
    } else if ((k === 's' || k === 'S') && !ui.localResult && !ui.submitting) {
      e.preventDefault();
      submitShow();
    } else if ((k === 'n' || k === 'N' || k === 'ArrowRight') && canNext) {
      e.preventDefault();
      const actionId = `${qid}-nav-${Date.now()}`;
      setTriggerValue('action', { id: actionId, type: 'nav', direction: 'next', qid });
    } else if ((k === 'p' || k === 'P' || k === 'ArrowLeft') && canPrev) {
      e.preventDefault();
      const actionId = `${qid}-nav-${Date.now()}`;
      setTriggerValue('action', { id: actionId, type: 'nav', direction: 'prev', qid });
    }
  }

  if (window.__certFlashcardKeyHandler) {
    window.removeEventListener('keydown', window.__certFlashcardKeyHandler);
  }
  window.__certFlashcardKeyHandler = onKeyDown;
  window.addEventListener('keydown', onKeyDown);

  render();

  if (!getCachedAnswer(qid) && !ui.localResult && ui.prefetchSentForQid !== qid) {
    const elapsed = Date.now() - ui.dwellStartedAt;
    const remaining = Math.max(0, dwellMs - elapsed);
    ui.timerId = setTimeout(() => {
      ui.timerId = null;
      if (ui.activeQid === qid && !ui.localResult && ui.prefetchSentForQid !== qid) {
        ui.prefetchSentForQid = qid;
        setTriggerValue('prefetch', { qid, ts: Date.now() });
      }
    }, remaining);
  }

  return () => {
    if (ui.timerId !== null) {
      clearTimeout(ui.timerId);
      ui.timerId = null;
    }
    if (window.__certFlashcardKeyHandler === onKeyDown) {
      window.removeEventListener('keydown', onKeyDown);
      window.__certFlashcardKeyHandler = null;
    }
  };
}
""",
    )


# ------------------------------------------------
# Flashcard
# ------------------------------------------------
q = order[i]
qid = q["question_id"]
correct_texts = {a["text"] for a in q["answers"] if a["isCorrect"]}
multi = len(correct_texts) > 1

key = f"shuffled-{qid}"
if key not in st.session_state:
    st.session_state[key] = random.Random(f"{seed}-{qid}" if seed else None).sample(q["answers"], len(q["answers"]))
answers = st.session_state[key]
attempt = attempts.get(qid)
revealed_qids = st.session_state.setdefault("revealed_qids", set())
is_revealed = qid in revealed_qids
answer_overrides = study_state.get("answer_overrides") or {}
reverted_versions = st.session_state.get("reverted_cache_versions") or {}
cache_version = (answer_overrides.get(qid) or {}).get("updated_at") or reverted_versions.get(qid) or "v1"
is_bookmarked = qid in bookmarks_set
is_due = qid in due_qids_set

st.progress((i + 1) / total, text=f"Question {i + 1} of {total}")

with st.container(border=True):
    hdr_l, hdr_r = st.columns([4, 1.1])
    meta_parts = [q["section_name"], qid]
    if is_due:
        meta_parts.append("🔁 Due for review")
    if notes_map.get(qid):
        meta_parts.append("📝 Note")
    hdr_l.caption(" · ".join(meta_parts))
    if hdr_r.button(
        "Saved" if is_bookmarked else "Bookmark",
        icon=":material/bookmark:" if is_bookmarked else ":material/bookmark_border:",
        type="primary" if is_bookmarked else "secondary",
        key=f"fc-bm-{qid}",
        width="stretch",
    ):
        _mutate_study_state(storage.toggle_bookmark, qid)
        st.rerun()

    if multi:
        st.badge(f"Select {len(correct_texts)}", icon=":material/checklist:", color="violet")
    render_question_prompt(q["prompt"])
    st.write("")

    if attempt is None and not is_revealed:
        prefetched_qids = st.session_state.setdefault("prefetched_qids", set())
        answer_payload = (
            {
                "qid": qid,
                "correct_texts": [a["text"] for a in answers if a["isCorrect"]],
                "answers": [
                    {
                        "text": a["text"],
                        "isCorrect": bool(a["isCorrect"]),
                        "explanation": a.get("explanation") or "",
                    }
                    for a in answers
                ],
            }
            if qid in prefetched_qids
            else None
        )
        fc_comp = _get_flashcard_question_component()
        fc_res = fc_comp(
            key="flashcard_question_bridge",
            data={
                "qid": qid,
                "multi": multi,
                "options": [{"text": a["text"]} for a in answers],
                "dwell_ms": 5000,
                "cache_key": storage.ANSWER_CACHE_STORAGE_KEY,
                "cache_version": cache_version,
                "reset_seq": st.session_state.get("flashcard_reset_seq", 0),
                "can_prev": i > 0,
                "can_next": i < total - 1,
                "answer_payload": answer_payload,
            },
            on_prefetch_change=lambda: None,
            on_action_change=lambda: None,
        )

        action = getattr(fc_res, "action", None)
        handled_actions = st.session_state.setdefault("handled_fc_actions", [])
        if (
            isinstance(action, dict)
            and action.get("qid") == qid
            and action.get("id") not in handled_actions
        ):
            if action.get("id"):
                handled_actions.append(action["id"])
                if len(handled_actions) > 50:
                    del handled_actions[:-50]
            if action.get("type") == "check":
                selected = [opt for opt in (action.get("selected") or []) if isinstance(opt, str)]
                if selected:
                    _submit_flashcard_check(q, selected)
                    st.rerun()
            elif action.get("type") == "show":
                revealed_qids.add(qid)
                st.rerun()
            elif action.get("type") == "nav":
                direction = action.get("direction")
                if direction == "next" and i < total - 1:
                    st.session_state.index += 1
                    st.rerun()
                elif direction == "prev" and i > 0:
                    st.session_state.index -= 1
                    st.rerun()

        prefetch_req = getattr(fc_res, "prefetch", None)
        if (
            isinstance(prefetch_req, dict)
            and prefetch_req.get("qid") == qid
            and qid not in prefetched_qids
        ):
            prefetched_qids.add(qid)
            st.rerun()
    else:
        if attempt is not None:
            if attempt["correct"]:
                st.success("Correct!", icon="✅")
            else:
                st.error("Not quite. The correct answer is marked below.", icon="❌")
        else:
            st.info("Answer revealed (not counted in your score).", icon="👀")

        if qid in st.session_state.get("corrected_notices", {}) or qid in answer_overrides:
            st.info("Answer key updated permanently based on the explanation.", icon="🛠️")

        picked_set = set(attempt["selected"]) if attempt is not None else set()
        for a in answers:
            picked = a["text"] in picked_set
            icon = (
                ":green[:material/check_circle:]"
                if a["isCorrect"]
                else ":red[:material/cancel:]"
                if picked
                else ":gray[:material/radio_button_unchecked:]"
            )
            text = md(a["text"])
            st.markdown(
                f"{icon} {f'**{text}**' if a['isCorrect'] else text}"
                + (" — *your answer*" if picked else "")
            )
            if a["explanation"]:
                st.caption(md(a["explanation"]))

        dom_label = practice_exam.question_domain_label(q)
        srs_rec = srs_map.get(qid)
        srs_info = f" · Next review: {int(round(srs_rec.get('interval', 0)))}d" if srs_rec and srs_rec.get("interval", 0) >= 1 else (" · Due today" if srs_rec else "")
        st.caption(f"Domain: **{dom_label}**{srs_info}")

        act_cols = st.columns([1, 1, 2]) if qid in answer_overrides else None
        if act_cols is not None:
            if act_cols[0].button("Try again", icon=":material/refresh:", key=f"retry-{qid}", width="stretch"):
                revealed_qids.discard(qid)
                if attempt is not None:
                    _flush_background_saves(qid)
                    _mutate_study_state(storage.clear_attempt, qid)
                st.session_state.flashcard_reset_seq = st.session_state.get("flashcard_reset_seq", 0) + 1
                st.rerun()
            if act_cols[1].button("Revert answer", icon=":material/undo:", key=f"revert-{qid}", width="stretch"):
                _flush_background_saves(qid)
                _mutate_study_state(storage.revert_answer_override, q, data_dir=None)
                load_questions.clear()
                st.session_state.pop(f"shuffled-{qid}", None)
                st.session_state.get("corrected_notices", {}).pop(qid, None)
                st.session_state.setdefault("reverted_cache_versions", {})[qid] = str(time.time())
                st.session_state.get("prefetched_qids", set()).discard(qid)
                st.rerun()
        elif st.button("Try again", icon=":material/refresh:", key=f"retry-{qid}"):
            revealed_qids.discard(qid)
            if attempt is not None:
                _flush_background_saves(qid)
                _mutate_study_state(storage.clear_attempt, qid)
            st.session_state.flashcard_reset_seq = st.session_state.get("flashcard_reset_seq", 0) + 1
            st.rerun()

        if attempt is not None:
            r_cols = st.columns(4)
            ratings = [(1, "Again (today)"), (2, "Hard"), (3, "Good"), (4, "Easy")]
            for idx_r, (qual, r_label) in enumerate(ratings):
                cur_q = (srs_rec or {}).get("last_quality")
                if r_cols[idx_r].button(
                    r_label,
                    key=f"srs-{qual}-{qid}",
                    type="primary" if cur_q == qual else "secondary",
                    width="stretch",
                ):
                    _mutate_study_state(storage.rate_srs, qid, qual, q["section_name"])
                    st.rerun()

        # Personal Study Note
        existing_note = notes_map.get(qid, "")
        with st.expander("📝 Personal Note" + (" (saved)" if existing_note else ""), expanded=bool(existing_note)):
            with st.form(f"note-form-{qid}"):
                note_val = st.text_area(
                    "Note",
                    value=existing_note,
                    height=80,
                    placeholder="Jot down key distinction, CLI flag, or mnemonic...",
                    label_visibility="collapsed",
                )
                if st.form_submit_button("Save Note", icon=":material/save:"):
                    _mutate_study_state(storage.save_note, qid, note_val)
                    st.rerun()

        render_ai_explanation_block(q, attempt, st.session_state.explanations)

# ------------------------------------------------
# Navigation
# ------------------------------------------------
prev_col, _, next_col = st.columns([1, 2, 1])
if prev_col.button("Previous", icon=":material/arrow_back:", width="stretch", disabled=i == 0, shortcut="P"):
    st.session_state.index -= 1
    st.rerun()
if next_col.button(
    "Next",
    icon=":material/arrow_forward:",
    icon_position="right",
    width="stretch",
    type="primary" if (attempt or is_revealed) else "secondary",
    disabled=i == total - 1,
    shortcut="N",
):
    st.session_state.index += 1
    st.rerun()
