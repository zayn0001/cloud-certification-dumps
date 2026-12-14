"""Supabase Storage persistence for AI-generated question explanations.

Uses the shared Supabase project's private `default` bucket under an app-specific
prefix (`cloud-certification-dumps/`), matching openGym / openKCal / bms_watch.
"""

from datetime import datetime, timezone
import json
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


def _object_url() -> tuple[str, str]:
    url, key, bucket, prefix = _storage_config()
    if not key:
        raise RuntimeError("SUPABASE_SECRET_KEY is not configured.")
    object_path = f"{prefix}/{EXPLANATIONS_FILENAME}" if prefix else EXPLANATIONS_FILENAME
    encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in object_path.split("/"))
    return f"{url}/storage/v1/object/{urllib.parse.quote(bucket, safe='')}/{encoded_path}", key


def _is_not_found(err: urllib.error.HTTPError, body: str) -> bool:
    return err.code == 404 or (err.code == 400 and ("not_found" in body or "NoSuchKey" in body))


def load_explanations() -> dict[str, dict]:
    """Fetch all stored explanations keyed by question_id from Supabase Storage."""
    if not is_configured():
        return {}
    url, key = _object_url()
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
        body = e.read().decode("utf-8", errors="replace")
        if _is_not_found(e, body):
            return {}
        raise RuntimeError(f"Supabase Storage read failed ({e.code}): {body[:200]}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Supabase Storage read failed: {e.reason}") from None

    if not raw.strip():
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _write_explanations(data: dict[str, dict]) -> None:
    url, key = _object_url()
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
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
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Supabase Storage write failed ({e.code}): {body[:200]}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Supabase Storage write failed: {e.reason}") from None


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
    """Merge and persist an explanation for a question in Supabase Storage."""
    latest = load_explanations()
    qid = question["question_id"]
    latest[qid] = build_record(question, explanation_text, model, trigger, existing=latest.get(qid))
    _write_explanations(latest)
    return latest


def delete_explanation(question_id: str) -> dict[str, dict]:
    """Remove a stored explanation from Supabase Storage and return the updated map."""
    latest = load_explanations()
    if question_id in latest:
        latest.pop(question_id)
        _write_explanations(latest)
    return latest
