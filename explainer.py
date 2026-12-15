"""Gemini API client for generating detailed explanations and flashcard cheat sheets."""

from datetime import datetime, timezone
import json
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid

from config import DEFAULT_GEMINI_MODEL, get_setting


def is_configured() -> bool:
    """Return True when GEMINI_API_KEY is available."""
    return bool(get_setting("GEMINI_API_KEY", ""))


def get_model_name() -> str:
    """Return the configured Gemini model name."""
    return get_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


def _call_gemini(
    prompt: str,
    model: str | None = None,
    temperature: float = 0.3,
    response_mime_type: str | None = None,
) -> tuple[str, str]:
    """Send a prompt to Gemini generateContent and return (text, model_used)."""
    api_key = get_setting("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    model_name = model or get_model_name()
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
    return _call_gemini(build_prompt(question), model=model, temperature=0.3)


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
