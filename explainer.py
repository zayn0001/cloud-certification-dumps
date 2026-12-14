"""Gemini API client for generating detailed cloud certification explanations."""

import json
import urllib.error
import urllib.parse
import urllib.request

from config import DEFAULT_GEMINI_MODEL, get_setting


def is_configured() -> bool:
    """Return True when GEMINI_API_KEY is available."""
    return bool(get_setting("GEMINI_API_KEY", ""))


def get_model_name() -> str:
    """Return the configured Gemini model name."""
    return get_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


def build_prompt(question: dict) -> str:
    """Build an exam-focused prompt explaining why the correct answer is right."""
    options_lines = []
    for idx, ans in enumerate(question["answers"], start=1):
        status = "CORRECT" if ans["isCorrect"] else "INCORRECT"
        note = f" (dataset note: {ans['explanation']})" if ans.get("explanation") else ""
        options_lines.append(f"{idx}. [{status}] {ans['text']}{note}")

    options_block = "\n".join(options_lines)
    return (
        f"You are an expert cloud certification instructor for '{question['section_name']}'.\n"
        "A student wants a clear, detailed explanation for the following exam question.\n\n"
        f"Question:\n{question['prompt']}\n\n"
        f"Options:\n{options_block}\n\n"
        "Write a well-structured Markdown explanation with these sections:\n"
        "1. **Why the Correct Answer is Right**: Explain the exact cloud service behavior, feature, or architectural rule that makes the correct option(s) right.\n"
        "2. **Why the Other Options are Incorrect**: Briefly explain why each incorrect option does not fit the scenario.\n"
        "3. **Exam Takeaway**: 1–2 concise bullet points to remember on exam day.\n\n"
        "Keep it accurate, concrete, and directly focused on this question."
    )


def generate_explanation(question: dict, model: str | None = None) -> tuple[str, str]:
    """Call Gemini generateContent and return (explanation_markdown, model_used)."""
    api_key = get_setting("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    model_name = model or get_model_name()
    encoded_model = urllib.parse.quote(model_name, safe="")
    encoded_key = urllib.parse.quote(api_key, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{encoded_model}:generateContent?key={encoded_key}"

    body = {
        "contents": [{"role": "user", "parts": [{"text": build_prompt(question)}]}],
        "generationConfig": {"temperature": 0.3},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini API error ({e.code}): {err_body[:300]}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Gemini API request failed: {e.reason}") from None

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini returned no explanation candidates.")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        raise RuntimeError("Gemini returned an empty explanation.")
    return text, model_name
