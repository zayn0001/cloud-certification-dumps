"""Domain-weighted sampling and scoring helpers for Practice Exam mode."""

from datetime import datetime, timezone
import random
import re
import time
import uuid

# Official exam-guide domain weights keyed by section_name -> [(tag_slug, display_label, weight), ...]
EXAM_DOMAINS: dict[str, list[tuple[str, str, float]]] = {
    "Google Cloud Professional ML Engineer": [
        ("architecting_low_code_ai_solutions", "1. Architecting low-code AI solutions", 13.0),
        ("collaborating_within_and_across_teams_to_manage_data_and_models", "2. Collaborating to manage data and models", 16.0),
        ("scaling_prototypes_into_ml_models", "3. Scaling prototypes into ML models", 21.0),
        ("serving_and_scaling_models", "4. Serving and scaling models", 20.0),
        ("automating_and_orchestrating_ml_pipelines", "5. Automating and orchestrating ML pipelines", 18.0),
        ("monitoring_ai_solutions", "6. Monitoring AI solutions", 13.0),
    ],
    "Google Cloud Professional Cloud Architect": [
        ("designing_and_planning_a_cloud_solution_architecture", "1. Designing and planning architecture", 25.0),
        ("managing_and_provisioning_a_cloud_solution_infrastructure", "2. Managing and provisioning infrastructure", 17.5),
        ("designing_for_security_and_compliance", "3. Designing for security and compliance", 17.5),
        ("analyzing_and_optimizing_technical_and_business_processes", "4. Analyzing and optimizing processes", 15.0),
        ("managing_implementation", "5. Managing implementation", 12.5),
        ("ensuring_solution_and_operations_excellence", "6. Ensuring solution & ops excellence", 12.5),
    ],
}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def question_domain_label(question: dict) -> str:
    """Return the official domain label for a question if tagged, else its section_name or General."""
    section = question.get("section_name", "")
    domains = EXAM_DOMAINS.get(section)
    if not domains:
        return section or "General"
    tag_slugs = {_slug(t) for t in (question.get("tags") or [])}
    for slug_key, label, _ in domains:
        if slug_key in tag_slugs:
            return label
    return "General / Other"


def _largest_remainder_allocate(buckets: list[dict], total_n: int) -> list[dict]:
    """Allocate `total_n` items across buckets proportionally to `weight` (capped by `available`)."""
    active = [b for b in buckets if b["available"] > 0]
    if not active or total_n <= 0:
        return buckets

    target_total = min(total_n, sum(b["available"] for b in active))
    weight_sum = sum(b["weight"] for b in active)
    if weight_sum <= 0:
        for b in active:
            b["weight"] = float(b["available"])
        weight_sum = sum(b["weight"] for b in active)

    shares = []
    for b in active:
        exact = target_total * b["weight"] / weight_sum
        take = min(int(exact), b["available"])
        b["target"] = take
        shares.append((exact - int(exact), b))

    remaining = target_total - sum(b["target"] for b in active)
    shares.sort(key=lambda item: item[0], reverse=True)
    while remaining > 0:
        progressed = False
        for _, b in shares:
            if remaining == 0:
                break
            if b["target"] < b["available"]:
                b["target"] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return buckets


def build_exam_plan(questions: list[dict], section_names: list[str], total_n: int) -> list[dict]:
    """Return an allocation plan showing how `total_n` questions are drawn across domains or exams."""
    pool = [q for q in questions if q.get("section_name") in set(section_names)]
    if not pool:
        return []

    target_n = min(max(1, total_n), len(pool))
    if len(section_names) == 1 and section_names[0] in EXAM_DOMAINS:
        section = section_names[0]
        domains = EXAM_DOMAINS[section]
        buckets_by_label: dict[str, list[dict]] = {label: [] for _, label, _ in domains}
        other: list[dict] = []
        for q in pool:
            lbl = question_domain_label(q)
            if lbl in buckets_by_label:
                buckets_by_label[lbl].append(q)
            else:
                other.append(q)

        tagged_count = sum(len(v) for v in buckets_by_label.values())
        if tagged_count >= min(target_n, len(domains) * 2):
            plan = [
                {"label": label, "weight": weight, "available": len(buckets_by_label[label]), "target": 0, "_pool": buckets_by_label[label]}
                for _, label, weight in domains
            ]
            _largest_remainder_allocate(plan, min(target_n, tagged_count))
            leftover = target_n - sum(row["target"] for row in plan)
            if leftover > 0 and other:
                plan.append({"label": "General / Other", "weight": 0.0, "available": len(other), "target": min(leftover, len(other)), "_pool": other})
            return [row for row in plan if row["available"] > 0]

    # Fallback: proportional/even split across selected exam sections
    by_sec: dict[str, list[dict]] = {}
    for q in pool:
        by_sec.setdefault(q["section_name"], []).append(q)
    plan = [
        {"label": sec, "weight": 1.0, "available": len(qs), "target": 0, "_pool": qs}
        for sec, qs in sorted(by_sec.items())
    ]
    return _largest_remainder_allocate(plan, target_n)


def draw_exam_questions(
    questions: list[dict],
    section_names: list[str],
    total_n: int,
    prioritize_unseen_or_wrong: bool = False,
    attempts: dict | None = None,
    seed: int | None = None,
) -> list[dict]:
    """Sample `total_n` questions according to the exam plan and return them shuffled."""
    rng = random.Random(seed)
    plan = build_exam_plan(questions, section_names, total_n)
    attempts = attempts or {}
    picked: list[dict] = []
    seen_ids: set[str] = set()

    for row in plan:
        need = row["target"]
        if need <= 0:
            continue
        candidates = [q for q in row["_pool"] if q["question_id"] not in seen_ids]
        if prioritize_unseen_or_wrong:
            unseen = [q for q in candidates if q["question_id"] not in attempts]
            wrong = [q for q in candidates if q["question_id"] in attempts and not attempts[q["question_id"]].get("correct")]
            correct = [q for q in candidates if q["question_id"] in attempts and attempts[q["question_id"]].get("correct")]
            rng.shuffle(unseen)
            rng.shuffle(wrong)
            rng.shuffle(correct)
            ordered = unseen + wrong + correct
        else:
            ordered = list(candidates)
            rng.shuffle(ordered)

        chosen = ordered[:need]
        for q in chosen:
            seen_ids.add(q["question_id"])
            picked.append(q)

    rng.shuffle(picked)
    return picked


def create_exam_session(
    questions: list[dict],
    section_names: list[str],
    total_n: int,
    duration_min: int,
    prioritize_unseen_or_wrong: bool = False,
    attempts: dict | None = None,
    now_ts: float | None = None,
    seed: int | None = None,
) -> dict:
    """Build a new active practice exam session dict."""
    drawn = draw_exam_questions(
        questions,
        section_names,
        total_n=total_n,
        prioritize_unseen_or_wrong=prioritize_unseen_or_wrong,
        attempts=attempts,
        seed=seed,
    )
    started = float(now_ts if now_ts is not None else time.time())
    return {
        "id": f"exam-{uuid.uuid4().hex[:10]}",
        "sections": list(section_names),
        "question_ids": [q["question_id"] for q in drawn],
        "answers": {},
        "marked": [],
        "index": 0,
        "duration_min": int(duration_min),
        "started_at": started,
        "ends_at": started + int(duration_min) * 60.0,
        "submitted_at": None,
        "auto_submitted": False,
        "result": None,
    }


def score_exam(
    exam_session: dict,
    questions_by_id: dict[str, dict],
    now_ts: float | None = None,
    auto_submitted: bool = False,
) -> tuple[dict, dict, list[tuple[dict, list[str], bool]]]:
    """Score a practice exam session and produce updated session, history entry, and attempt records."""
    at_ts = min(float(now_ts if now_ts is not None else time.time()), float(exam_session["ends_at"]))
    qids = [qid for qid in exam_session.get("question_ids", []) if qid in questions_by_id]
    user_answers = exam_session.get("answers") or {}

    correct_count = 0
    by_domain: dict[str, list[int]] = {}
    answered_records: list[tuple[dict, list[str], bool]] = []

    for qid in qids:
        q = questions_by_id[qid]
        correct_set = {a["text"] for a in q["answers"] if a["isCorrect"]}
        picked = list(user_answers.get(qid) or [])
        is_ok = bool(picked) and set(picked) == correct_set
        if is_ok:
            correct_count += 1
        dom = question_domain_label(q)
        bucket = by_domain.setdefault(dom, [0, 0])
        bucket[1] += 1
        if is_ok:
            bucket[0] += 1
        if picked:
            answered_records.append((q, picked, is_ok))

    total = len(qids)
    pct = round(correct_count * 100 / total) if total else 0
    minutes_used = max(1, round((at_ts - float(exam_session["started_at"])) / 60.0))

    result = {
        "correct": correct_count,
        "total": total,
        "pct": pct,
        "minutes_used": minutes_used,
        "by_domain": by_domain,
    }
    updated = dict(exam_session)
    updated["submitted_at"] = at_ts
    updated["auto_submitted"] = bool(auto_submitted)
    updated["result"] = result

    history_entry = {
        "id": updated["id"],
        "sections": list(updated.get("sections") or []),
        "correct": correct_count,
        "total": total,
        "pct": pct,
        "minutes_used": minutes_used,
        "auto_submitted": bool(auto_submitted),
        "by_domain": by_domain,
        "submitted_at": datetime.fromtimestamp(at_ts, tz=timezone.utc).isoformat(),
    }
    return updated, history_entry, answered_records
