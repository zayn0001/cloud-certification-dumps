"""Gemini API client for generating detailed explanations and flashcard cheat sheets."""

from datetime import datetime, timezone
import json
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid

from config import DEFAULT_GEMINI_FALLBACK_MODELS, DEFAULT_GEMINI_MODEL, get_setting


def is_configured() -> bool:
    """Return True when GEMINI_API_KEY is available."""
    return bool(get_setting("GEMINI_API_KEY", ""))


def get_model_name() -> str:
    """Return the configured Gemini model name."""
    return get_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


def get_model_candidates(primary_model: str | None = None) -> list[str]:
    """Return ordered, deduplicated Gemini models to try (primary first, then fallbacks)."""
    primary = (primary_model or get_model_name()).strip()
    raw_fallbacks = get_setting("GEMINI_FALLBACK_MODELS", "")
    fallbacks = (
        [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
        if raw_fallbacks
        else list(DEFAULT_GEMINI_FALLBACK_MODELS)
    )
    candidates: list[str] = []
    for name in [primary, *fallbacks]:
        if name and name not in candidates:
            candidates.append(name)
    return candidates


class _RetryableModelError(RuntimeError):
    """Raised when a model is overloaded, rate-limited, unavailable, or times out."""


_RETRYABLE_STATUS_CODES = {404, 408, 429, 500, 502, 503, 504}
_RETRYABLE_BODY_RE = re.compile(
    r"(?:high demand|overloaded|unavailable|resource_exhausted|rate limit|quota|try again|model .* not found)",
    re.I,
)


def _is_retryable_http_error(status_code: int, err_body: str) -> bool:
    return status_code in _RETRYABLE_STATUS_CODES or bool(_RETRYABLE_BODY_RE.search(err_body or ""))


def _call_single_model(
    api_key: str,
    model_name: str,
    prompt: str,
    temperature: float,
    response_mime_type: str | None,
) -> str:
    encoded_model = urllib.parse.quote(model_name, safe="")
    encoded_key = urllib.parse.quote(api_key, safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{encoded_model}:generateContent?key={encoded_key}"

    gen_config: dict = {"temperature": temperature}
    if response_mime_type:
        gen_config["responseMimeType"] = response_mime_type

    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": gen_config,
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
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        finally:
            e.close()
        msg = f"Gemini API error ({e.code}): {err_body[:300]}"
        if _is_retryable_http_error(e.code, err_body):
            raise _RetryableModelError(msg) from None
        raise RuntimeError(msg) from None
    except (urllib.error.URLError, TimeoutError) as e:
        reason = getattr(e, "reason", str(e))
        raise _RetryableModelError(f"Gemini API request failed: {reason}") from None

    candidates = data.get("candidates") or []
    if not candidates:
        raise _RetryableModelError("Gemini returned no explanation candidates.")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        raise _RetryableModelError("Gemini returned an empty explanation.")
    return text


def _call_gemini(
    prompt: str,
    model: str | None = None,
    temperature: float = 0.3,
    response_mime_type: str | None = None,
) -> tuple[str, str]:
    """Send a prompt to Gemini generateContent, falling back across models on high demand/unavailability."""
    api_key = get_setting("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    errors: list[str] = []
    for candidate_model in get_model_candidates(model):
        try:
            text = _call_single_model(api_key, candidate_model, prompt, temperature, response_mime_type)
            return text, candidate_model
        except _RetryableModelError as e:
            errors.append(f"{candidate_model}: {e}")
            continue

    raise RuntimeError("All Gemini models unavailable (" + "; ".join(errors) + ")")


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
        "First, independently verify whether the option(s) marked [CORRECT] are actually right.\n"
        "Write a well-structured Markdown explanation with these sections:\n"
        "1. **Why the Correct Answer is Right**: Explain the exact cloud service behavior, feature, or architectural rule that makes the correct option(s) right.\n"
        "2. **Why the Other Options are Incorrect**: Briefly explain why each incorrect option does not fit the scenario.\n"
        "3. **Exam Takeaway**: 1–2 concise bullet points to remember on exam day.\n\n"
        "If the dataset's [CORRECT] marking is wrong or outdated, clearly state which option is actually correct in your explanation, "
        "and on the very last line output exactly:\n"
        "CORRECTED_ANSWERS: [2]\n"
        "(using the 1-based option number(s) that are truly correct, e.g. [1, 3] for multi-select). "
        "Omit the CORRECTED_ANSWERS line if the marked answer is already correct.\n\n"
        "Keep it accurate, concrete, and directly focused on this question."
    )


_CORRECTED_LINE_RE = re.compile(r"(?im)^\s*CORRECTED_ANSWERS\s*:\s*\[?([0-9,\s]+)\]?\s*$")

_CONTRADICTION_RE = re.compile(
    r"(?i)(?:"
    r"(?:dataset(?:'s)?|marked|stated|listed|given|provided)\s+(?:correct\s+)?answer\s+(?:is\s+)?(?:incorrect|wrong|outdated|inaccurate|not\s+correct)"
    r"|(?:incorrectly|wrongly)\s+marked\s+(?:as\s+)?correct"
    r"|(?:actual|true|real)\s+correct\s+answer\s+is"
    r"|the\s+correct\s+answer\s+is\s+(?:actually|not\s+the\s+(?:marked|one|listed|stated))"
    r")"
)


def extract_corrected_answers(question: dict, text: str) -> tuple[str, list[str] | None]:
    """Strip any CORRECTED_ANSWERS tag from `text` and return (clean_text, corrected_texts_or_None)."""
    matches = list(_CORRECTED_LINE_RE.finditer(text or ""))
    if not matches:
        return (text or "").strip(), None

    clean_text = _CORRECTED_LINE_RE.sub("", text).strip()
    raw_nums = matches[-1].group(1)
    answers = question.get("answers") or []
    indices: list[int] = []
    for part in raw_nums.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            idx = int(part)
        except ValueError:
            return clean_text, None
        if idx < 1 or idx > len(answers):
            return clean_text, None
        if idx not in indices:
            indices.append(idx)

    if not indices:
        return clean_text, None

    corrected_texts = [answers[idx - 1]["text"] for idx in indices]
    current_correct = {a["text"] for a in answers if a["isCorrect"]}
    if set(corrected_texts) == current_correct:
        return clean_text, None
    return clean_text, corrected_texts


def explanation_contradicts_answer(text: str) -> bool:
    """Return True when prose explicitly states the dataset's marked answer is wrong."""
    return bool(_CONTRADICTION_RE.search(text or ""))


def resolve_corrected_answers(
    question: dict,
    explanation_text: str,
    model: str | None = None,
) -> list[str] | None:
    """Ask Gemini to extract exact corrected option numbers from an explanation that disputes the dataset."""
    answers = question.get("answers") or []
    options_block = "\n".join(
        f"{idx}. [{'MARKED CORRECT' if a['isCorrect'] else 'MARKED INCORRECT'}] {a['text']}"
        for idx, a in enumerate(answers, start=1)
    )
    prompt = (
        "Inspect this question, its dataset answer markings, and the explanation below.\n"
        "Does the explanation explicitly conclude that the dataset's marked answer is wrong and a different option(s) is correct?\n\n"
        f"Options:\n{options_block}\n\n"
        f"Explanation:\n{explanation_text}\n\n"
        'Return ONLY JSON: {"disagrees_with_dataset": true/false, "correct_indices": [1-based integer option numbers]}'
    )
    raw, _ = _call_gemini(prompt, model=model, temperature=0.0, response_mime_type="application/json")
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not data.get("disagrees_with_dataset"):
        return None
    indices = data.get("correct_indices")
    if not isinstance(indices, list) or not indices:
        return None
    valid_texts: list[str] = []
    for item in indices:
        if not isinstance(item, int) or item < 1 or item > len(answers):
            return None
        txt = answers[item - 1]["text"]
        if txt not in valid_texts:
            valid_texts.append(txt)
    current_correct = {a["text"] for a in answers if a["isCorrect"]}
    if not valid_texts or set(valid_texts) == current_correct:
        return None
    return valid_texts


def generate_explanation(question: dict, model: str | None = None) -> tuple[str, str]:
    """Call Gemini generateContent and return (explanation_markdown, model_used)."""
    return _call_gemini(build_prompt(question), model=model, temperature=0.3)


def ask_followup(
    question: dict,
    explanation_text: str,
    user_question: str,
    model: str | None = None,
) -> tuple[str, str]:
    """Answer a student's follow-up question about a specific exam card."""
    cleaned_q = str(user_question or "").strip()
    if not cleaned_q:
        raise ValueError("Follow-up question cannot be empty.")

    options_block = "\n".join(
        f"{idx}. [{'CORRECT' if a['isCorrect'] else 'INCORRECT'}] {a['text']}"
        for idx, a in enumerate(question.get("answers") or [], start=1)
    )
    prompt = (
        f"You are an expert cloud certification tutor for '{question.get('section_name', '')}'.\n"
        "A student is studying the question below and asked a follow-up question.\n\n"
        f"Question ({question.get('question_id', '')}):\n{question.get('prompt', '')}\n\n"
        f"Options:\n{options_block}\n\n"
        + (f"Existing Explanation:\n{explanation_text.strip()}\n\n" if explanation_text.strip() else "")
        + f"Student Follow-up Question:\n{cleaned_q}\n\n"
        "Answer clearly and concisely in Markdown, directly addressing their question in the context of this exam question."
    )
    return _call_gemini(prompt, model=model, temperature=0.3)


def export_explanations_markdown(records: list[dict]) -> str:
    """Format saved explanation records into a clean Markdown study guide."""
    lines = ["# Saved Cloud Certification Explanations", ""]
    for rec in records:
        qid = rec.get("question_id", "")
        sec = rec.get("section_name", "")
        lines.append(f"## {qid} — {sec}")
        lines.append("")
        lines.append(str(rec.get("prompt") or "").strip())
        lines.append("")
        correct = rec.get("correct_answers") or []
        if correct:
            lines.append("**Correct Answer(s):**")
            for ans in correct:
                lines.append(f"- {ans}")
            lines.append("")
        expl = str(rec.get("explanation") or "").strip()
        if expl:
            lines.append(expl)
            lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def export_cheat_sheets_markdown(cards: list[dict]) -> str:
    """Format cheat-sheet flashcards into a clean Markdown study guide."""
    lines = ["# Cloud Certification Cheat Sheet Flashcards", ""]
    for card in cards:
        sec = card.get("section_name", "")
        topic = card.get("topic") or "General"
        status = "Mastered" if card.get("mastered") else "Needs review"
        lines.append(f"## {topic} ({sec} · {status})")
        lines.append("")
        lines.append(f"**Trap / Scenario:** {str(card.get('front') or '').strip()}")
        lines.append("")
        lines.append(f"**Exam Rule / Fix:** {str(card.get('back') or '').strip()}")
        keywords = card.get("keywords") or []
        if keywords:
            lines.append("")
            lines.append("**Keywords:** " + ", ".join(str(k) for k in keywords))
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _format_question_brief(q: dict) -> str:
    prompt_text = re.sub(r"^Case Study:.*?---\s*", "", q["prompt"], flags=re.DOTALL).strip()
    prompt_short = prompt_text[:500] + ("..." if len(prompt_text) > 500 else "")
    correct = [a["text"] for a in q["answers"] if a["isCorrect"]]
    wrong = [a["text"] for a in q["answers"] if not a["isCorrect"]]
    tags = ", ".join(q.get("tags") or [])
    return (
        f"- ID: {q['question_id']} | Exam: {q['section_name']}"
        + (f" | Tags: {tags}" if tags else "")
        + f"\n  Prompt: {prompt_short}\n"
        f"  Correct: {'; '.join(correct)}\n"
        f"  Distractors: {'; '.join(wrong[:3])}"
    )


def build_cheat_sheet_prompt(
    section_names: list[str],
    source_questions: list[dict],
    mode: str = "missed_questions",
    count: int = 10,
) -> str:
    """Build a prompt instructing Gemini to synthesize concise cheat-sheet flashcards as JSON."""
    exams_label = ", ".join(section_names)
    focus_note = (
        "These are questions the student answered INCORRECTLY. Identify the exact misconception, "
        "exam trap, or service confusion behind each cluster of mistakes and write the decisive rule that fixes it."
        if mode == "missed_questions"
        else "These are representative questions from the exam bank. Extract the highest-yield exam decision rules, "
        "service comparisons, and trigger keywords a candidate must know on exam day."
    )
    q_blocks = "\n".join(_format_question_brief(q) for q in source_questions[:35])
    return (
        f"You are an expert cloud certification coach for: {exams_label}.\n"
        f"{focus_note}\n\n"
        f"Create {count} high-yield **flashcard cheat sheet** items.\n"
        "Return ONLY a JSON array (no markdown outside the JSON) where each object has these exact keys:\n"
        '- "topic": short domain or concept group (2-5 words, e.g. "Serving & Scaling", "IAM & Security")\n'
        '- "front": the exam trap, bottleneck, or decision trigger scenario (1-2 crisp sentences)\n'
        '- "back": the exact rule / service choice that wins on the exam and why distractors fail (2-4 crisp sentences)\n'
        '- "keywords": array of 2-5 short trigger keywords or service names\n'
        '- "question_ids": array of matching question IDs from the list below (1-4 IDs)\n\n'
        f"Source questions:\n{q_blocks}"
    )


def parse_cheat_sheet_cards(
    raw_text: str,
    default_section: str,
    questions_by_id: dict[str, dict],
    source: str,
    model_used: str,
) -> list[dict]:
    """Parse Gemini's JSON cheat-sheet response into normalized flashcard dicts."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        arr_match = re.search(r"\[[\s\S]*\]", cleaned)
        if not arr_match:
            raise RuntimeError("Gemini did not return valid JSON for cheat sheet cards.") from None
        try:
            parsed = json.loads(arr_match.group(0))
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Could not parse cheat sheet JSON: {e}") from None

    if not isinstance(parsed, list):
        raise RuntimeError("Cheat sheet response must be a JSON array.")

    now = datetime.now(timezone.utc).isoformat()
    cards: list[dict] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        front = str(item.get("front") or "").strip()
        back = str(item.get("back") or "").strip()
        if not front or not back:
            continue
        topic = str(item.get("topic") or "General").strip() or "General"
        keywords = [str(k).strip() for k in (item.get("keywords") or []) if str(k).strip()][:6]
        qids = [str(qid).strip() for qid in (item.get("question_ids") or []) if str(qid).strip() in questions_by_id]
        section = questions_by_id[qids[0]]["section_name"] if qids else default_section
        cards.append({
            "card_id": f"cs-{uuid.uuid4().hex[:10]}",
            "section_name": section,
            "topic": topic,
            "front": front,
            "back": back,
            "keywords": keywords,
            "question_ids": qids,
            "source": source,
            "model": model_used,
            "mastered": False,
            "created_at": now,
        })

    if not cards:
        raise RuntimeError("Gemini returned no usable cheat sheet cards.")
    return cards


def generate_cheat_sheet(
    section_names: list[str],
    source_questions: list[dict],
    questions_by_id: dict[str, dict],
    mode: str = "missed_questions",
    count: int = 10,
    model: str | None = None,
) -> tuple[list[dict], str]:
    """Generate structured flashcard cheat sheet cards via Gemini."""
    if not source_questions:
        raise RuntimeError("No source questions available to build a cheat sheet.")
    prompt = build_cheat_sheet_prompt(section_names, source_questions, mode=mode, count=count)
    raw_text, model_used = _call_gemini(
        prompt,
        model=model,
        temperature=0.25,
        response_mime_type="application/json",
    )
    default_section = section_names[0] if section_names else source_questions[0]["section_name"]
    cards = parse_cheat_sheet_cards(raw_text, default_section, questions_by_id, source=mode, model_used=model_used)
    return cards, model_used
