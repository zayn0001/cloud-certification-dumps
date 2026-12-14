from collections import deque
import json
from pathlib import Path
import random
import re

import streamlit as st

import explainer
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


def md(text):
    """Render plain question text as Markdown: keep line breaks, don't treat `$` as LaTeX."""
    return text.replace("$", "\\$").replace("\n", "  \n")


def safe_markdown(text):
    """Escape `$` outside code spans/blocks so currency values don't render as LaTeX."""
    parts = re.split(r"(```[\s\S]*?```|`[^`\n]+`)", text)
    for idx in range(0, len(parts), 2):
        parts[idx] = parts[idx].replace("$", "\\$")
    return "".join(parts)


def get_explanations(force_refresh: bool = False) -> dict[str, dict]:
    """Return cached Supabase Storage explanations, loading on first access."""
    if force_refresh or "explanations" not in st.session_state:
        try:
            st.session_state.explanations = storage.load_explanations()
            st.session_state.pop("storage_error", None)
        except Exception as e:
            st.session_state.setdefault("explanations", {})
            st.session_state.storage_error = str(e)
    return st.session_state.explanations


def create_and_store_explanation(question: dict, trigger: str, force_regenerate: bool = False) -> bool:
    """Generate a Gemini explanation if missing (or regenerating) and persist to Supabase Storage."""
    qid = question["question_id"]
    ai_errors = st.session_state.setdefault("ai_errors", {})
    ai_errors.pop(qid, None)

    explanations = get_explanations()
    if not force_regenerate:
        if qid in explanations:
            return True
        if storage.is_configured():
            try:
                latest = storage.load_explanations()
                st.session_state.explanations = latest
                if qid in latest:
                    return True
            except Exception as e:
                st.session_state.storage_error = str(e)

    try:
        with st.spinner("Generating detailed explanation with Gemini..."):
            text, model_used = explainer.generate_explanation(question)
    except Exception as e:
        ai_errors[qid] = str(e)
        return False

    if storage.is_configured():
        try:
            st.session_state.explanations = storage.save_explanation(question, text, model_used, trigger)
            st.session_state.pop("storage_error", None)
            return True
        except Exception as e:
            st.session_state.storage_error = str(e)

    explanations = dict(st.session_state.get("explanations", {}))
    explanations[qid] = storage.build_record(question, text, model_used, trigger, existing=explanations.get(qid))
    st.session_state.explanations = explanations
    return True


def render_ai_explanation_block(question: dict, attempt: dict, explanations: dict[str, dict]):
    """Render stored Gemini explanation or controls to generate/regenerate it."""
    qid = question["question_id"]
    record = explanations.get(qid)
    ai_error = st.session_state.get("ai_errors", {}).get(qid)

    st.divider()
    if record:
        trigger_label = "Auto-generated (wrong answer)" if record.get("trigger") == "wrong_answer" else "Generated on demand"
        head_col, btn_col = st.columns([4, 1])
        head_col.markdown("#### ✨ Detailed Explanation")
        if btn_col.button("Regenerate", icon=":material/refresh:", key=f"regen-{qid}", width="stretch"):
            create_and_store_explanation(question, trigger=record.get("trigger", "correct_answer"), force_regenerate=True)
            st.rerun()
        st.markdown(safe_markdown(record["explanation"]))
        meta_bits = [bit for bit in (record.get("model"), trigger_label) if bit]
        if meta_bits:
            st.caption(" · ".join(meta_bits))
    else:
        if ai_error:
            st.warning(f"Could not generate explanation: {ai_error}")
        label = "Retry detailed explanation" if not attempt["correct"] else "Create detailed explanation"
        if st.button(label, icon=":material/auto_awesome:", key=f"explain-{qid}"):
            trigger = "wrong_answer" if not attempt["correct"] else "correct_answer"
            create_and_store_explanation(question, trigger=trigger)
            st.rerun()


def render_explanations_page(questions: list[dict], selected_sections: list[str], explanations: dict[str, dict]):
    """Render the saved explanations browser filtered by navbar/sidebar selection."""
    questions_by_id = {q["question_id"]: q for q in questions}

    top_left, top_right = st.columns([4, 1])
    top_left.subheader("Saved Explanations")
    if top_right.button("Refresh", icon=":material/sync:", width="stretch"):
        explanations = get_explanations(force_refresh=True)
        st.rerun()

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

            st.markdown(md(rec.get("prompt", "")))

            correct_answers = rec.get("correct_answers") or []
            if correct_answers:
                st.write("")
                for ans_text in correct_answers:
                    st.markdown(f":green[:material/check_circle:] **{md(ans_text)}**")

            st.divider()
            st.markdown(safe_markdown(rec.get("explanation", "")))

            act_left, act_mid, act_right = st.columns([3, 1, 1])
            updated = (rec.get("updated_at") or "")[:10]
            footer_parts = [p for p in (rec.get("model"), updated) if p]
            if footer_parts:
                act_left.caption(" · ".join(footer_parts))

            if qid in questions_by_id and act_mid.button("Regenerate", icon=":material/refresh:", key=f"lib-regen-{qid}", width="stretch"):
                create_and_store_explanation(
                    questions_by_id[qid],
                    trigger=rec.get("trigger", "correct_answer"),
                    force_regenerate=True,
                )
                st.rerun()

            if act_right.button("Delete", icon=":material/delete:", key=f"lib-del-{qid}", width="stretch"):
                try:
                    if storage.is_configured():
                        st.session_state.explanations = storage.delete_explanation(qid)
                    else:
                        updated_map = dict(st.session_state.get("explanations", {}))
                        updated_map.pop(qid, None)
                        st.session_state.explanations = updated_map
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not delete explanation: {e}")


questions = load_questions()
if not questions:
    st.error("No question files found in `data/`.")
    st.stop()

explanations = get_explanations()

# ------------------------------------------------
# Sidebar: exam, order, storage status
# ------------------------------------------------
with st.sidebar:
    st.title("🧠 Cert Flashcards")
    sections = sorted({q["section_name"] for q in questions})
    selected_sections = st.multiselect("Exam", sections, default=sections[:1], placeholder="Choose an exam")
    seed = st.text_input("Shuffle seed", help="The same seed gives the same question order. Leave blank for random.").strip()

# ------------------------------------------------
# Top Navbar
# ------------------------------------------------
nav_options = ["Flashcards", "Explanations"]
if not st.session_state.get("navbar_selection"):
    st.session_state["navbar_selection"] = st.session_state.get("active_page", "Flashcards")
selected_nav = st.segmented_control(
    "Navigation",
    options=nav_options,
    format_func=lambda opt: (
        ":material/style: Flashcards"
        if opt == "Flashcards"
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

if active_page == "Explanations":
    with st.sidebar:
        st.divider()
        if storage.is_configured():
            st.caption(f"☁️ Supabase Storage · {len(explanations)} saved")
        else:
            st.caption("⚠️ Supabase Storage not configured (session-only)")
    render_explanations_page(questions, selected_sections, explanations)
    st.stop()

if not selected_sections:
    st.info("👈 Choose an exam in the sidebar to start.")
    st.stop()

# Reshuffle only when the exam selection or seed changes, not on every click
state_key = (seed, tuple(selected_sections))
if st.session_state.get("state_key") != state_key:
    order = [q for q in questions if q["section_name"] in selected_sections]
    random.Random(seed or None).shuffle(order)
    st.session_state.update(state_key=state_key, order=order, index=0, attempts={}, recent=deque(maxlen=10))

order = st.session_state.order
attempts = st.session_state.attempts
total = len(order)
i = st.session_state.index

with st.sidebar:
    jump = st.number_input("Go to question", min_value=1, max_value=total, value=i + 1, step=1)
    if st.button("Go", width="stretch"):
        st.session_state.index = jump - 1
        st.rerun()

    if attempts:
        st.divider()
        st.subheader("📊 Performance")
        recent = st.session_state.recent
        c1, c2 = st.columns(2)
        c1.metric("Overall", f"{sum(a['correct'] for a in attempts.values()) / len(attempts):.0%}")
        c2.metric("Last 10", f"{sum(recent) / len(recent):.0%}")
        st.caption(f"{len(attempts)} of {total} answered")

    st.divider()
    if storage.is_configured():
        st.caption(f"☁️ Supabase Storage · {len(explanations)} saved")
    else:
        st.caption("⚠️ Supabase Storage not configured (session-only)")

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

st.progress((i + 1) / total, text=f"Question {i + 1} of {total}")

with st.container(border=True):
    st.caption(f"{q['section_name']} · {qid}")
    if multi:
        st.badge(f"Select {len(correct_texts)}", icon=":material/checklist:", color="violet")
    st.markdown(md(q["prompt"]))
    st.write("")

    if attempt is None:
        if multi:
            selected = [a["text"] for a in answers if st.checkbox(md(a["text"]), key=f"cb-{qid}-{a['text']}")]
        else:
            choice = st.radio(
                "Your answer",
                [a["text"] for a in answers],
                index=None,
                format_func=md,
                key=f"radio-{qid}",
                label_visibility="collapsed",
            )
            selected = [choice] if choice else []

        if st.button("Check answer", type="primary", icon=":material/check:", disabled=not selected, key=f"check-{qid}"):
            ok = set(selected) == correct_texts
            attempts[qid] = {"selected": selected, "correct": ok}
            st.session_state.recent.append(ok)
            if not ok:
                create_and_store_explanation(q, trigger="wrong_answer")
            st.rerun()
    else:
        if attempt["correct"]:
            st.success("Correct!", icon="✅")
        else:
            st.error("Not quite. The correct answer is marked below.", icon="❌")
        for a in answers:
            picked = a["text"] in attempt["selected"]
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
    type="primary" if attempt else "secondary",
    disabled=i == total - 1,
    shortcut="N",
):
    st.session_state.index += 1
    st.rerun()
