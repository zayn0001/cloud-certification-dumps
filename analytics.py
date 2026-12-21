"""Performance analytics, domain readiness, momentum, and blind-spot metrics."""

from datetime import datetime, timedelta, timezone

import practice_exam
import storage

MIN_DOMAIN_SAMPLES = 3
PASS_BENCHMARK_PCT = 70.0


def _parse_iso_date(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def compute_streaks(attempt_log: list[dict]) -> tuple[int, int]:
    """Return (current_correct_streak, best_correct_streak) from chronological attempt_log."""
    current = 0
    best = 0
    for entry in attempt_log:
        if entry.get("correct"):
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return current, best


def compute_rolling_accuracy(attempt_log: list[dict], window: int = 10) -> list[dict]:
    """Return chronological points of rolling accuracy (%) over `window` attempts."""
    if not attempt_log:
        return []
    points: list[dict] = []
    outcomes: list[int] = []
    for idx, entry in enumerate(attempt_log, start=1):
        outcomes.append(1 if entry.get("correct") else 0)
        recent = outcomes[-window:]
        pct = round(sum(recent) * 100 / len(recent), 1)
        points.append({"Attempt": idx, f"Rolling {window} Accuracy (%)": pct})
    return points


def compute_domain_breakdown(
    questions: list[dict],
    attempts: dict[str, dict],
    section_names: list[str],
) -> list[dict]:
    """Return per-domain (or per-exam if multi-exam/untagged) readiness rows."""
    target = set(section_names)
    pool = [q for q in questions if q.get("section_name") in target]
    if not pool:
        return []

    use_official = len(section_names) == 1 and section_names[0] in practice_exam.EXAM_DOMAINS
    weight_map: dict[str, float] = {}
    ordered_labels: list[str] = []
    if use_official:
        for _, label, wt in practice_exam.EXAM_DOMAINS[section_names[0]]:
            weight_map[label] = wt
            ordered_labels.append(label)

    buckets: dict[str, dict] = {}
    for q in pool:
        label = practice_exam.question_domain_label(q) if use_official else q["section_name"]
        row = buckets.setdefault(
            label,
            {
                "label": label,
                "weight": weight_map.get(label, 0.0),
                "total": 0,
                "answered": 0,
                "correct": 0,
                "wrong": 0,
            },
        )
        row["total"] += 1
        rec = attempts.get(q["question_id"])
        if rec is not None:
            row["answered"] += 1
            if rec.get("correct"):
                row["correct"] += 1
            else:
                row["wrong"] += 1

    rows = []
    for label in ordered_labels + [k for k in sorted(buckets) if k not in ordered_labels]:
        if label not in buckets:
            continue
        r = buckets[label]
        ans = r["answered"]
        acc = (r["correct"] / ans) if ans else None
        calibrated = ans >= MIN_DOMAIN_SAMPLES
        eff_weight = r["weight"] if r["weight"] > 0 else float(r["total"])
        priority_score = eff_weight * ((1.0 - acc) if acc is not None else 0.5)
        rows.append({
            **r,
            "accuracy": acc,
            "accuracy_pct": round(acc * 100, 1) if acc is not None else None,
            "coverage_pct": round(ans * 100 / r["total"], 1) if r["total"] else 0.0,
            "calibrated": calibrated,
            "priority_score": priority_score,
        })
    return rows


def compute_choice_type_stats(questions: list[dict], attempts: dict[str, dict]) -> dict[str, dict]:
    """Compare accuracy on single-answer (multiple_choice) vs multi-select questions."""
    stats = {
        "multiple_choice": {"label": "Single-answer", "answered": 0, "correct": 0, "total": 0},
        "multiple_select": {"label": "Multi-select", "answered": 0, "correct": 0, "total": 0},
    }
    for q in questions:
        ctype = q.get("question_choice_type") or "multiple_choice"
        bucket = stats.setdefault(ctype, {"label": ctype, "answered": 0, "correct": 0, "total": 0})
        bucket["total"] += 1
        rec = attempts.get(q["question_id"])
        if rec is not None:
            bucket["answered"] += 1
            if rec.get("correct"):
                bucket["correct"] += 1
    for bucket in stats.values():
        ans = bucket["answered"]
        bucket["accuracy_pct"] = round(bucket["correct"] * 100 / ans, 1) if ans else None
    return stats


def compute_weak_tags(
    questions: list[dict],
    attempts: dict[str, dict],
    min_answered: int = 2,
    limit: int = 8,
) -> list[dict]:
    """Return lowest-accuracy specific tags (excluding broad generic tags) with >= min_answered."""
    ignore = {
        "l1",
        "l2",
        "l3",
        "examtopics",
        "practice",
        "gcp_professional_cloud_architect",
        "gcp_associate_cloud_engineer",
        "az-104",
        "az_104",
        "aws_clf_c02",
    }
    by_tag: dict[str, dict] = {}
    for q in questions:
        rec = attempts.get(q["question_id"])
        if rec is None:
            continue
        for tag in q.get("tags") or []:
            if tag in ignore or tag.startswith("exam_guide_"):
                continue
            b = by_tag.setdefault(tag, {"tag": tag, "answered": 0, "correct": 0, "wrong": 0})
            b["answered"] += 1
            if rec.get("correct"):
                b["correct"] += 1
            else:
                b["wrong"] += 1

    candidates = [
        {
            **b,
            "accuracy_pct": round(b["correct"] * 100 / b["answered"], 1),
        }
        for b in by_tag.values()
        if b["answered"] >= min_answered
    ]
    candidates.sort(key=lambda item: (item["accuracy_pct"], -item["wrong"], -item["answered"]))
    return candidates[:limit]


def compute_daily_activity(attempt_log: list[dict], now: datetime | None = None, days: int = 14) -> list[dict]:
    """Return daily attempt counts and accuracy over the last `days` UTC days."""
    ref = now or datetime.now(timezone.utc)
    today = ref.date()
    day_buckets: dict = {today - timedelta(days=offset): {"answered": 0, "correct": 0} for offset in range(days - 1, -1, -1)}

    for entry in attempt_log:
        dt = _parse_iso_date(entry.get("at", ""))
        if dt is None:
            continue
        d = dt.date()
        if d in day_buckets:
            day_buckets[d]["answered"] += 1
            if entry.get("correct"):
                day_buckets[d]["correct"] += 1

    return [
        {
            "Date": d.strftime("%m-%d"),
            "Answered": vals["answered"],
            "Correct": vals["correct"],
        }
        for d, vals in day_buckets.items()
    ]


def compute_recovery_count(attempt_log: list[dict]) -> int:
    """Count distinct questions that were missed previously and later answered correctly."""
    missed_before: set[str] = set()
    recovered: set[str] = set()
    for entry in attempt_log:
        qid = entry.get("question_id")
        if not qid:
            continue
        if entry.get("correct"):
            if qid in missed_before:
                recovered.add(qid)
        else:
            missed_before.add(qid)
    return len(recovered)


def compute_exam_analytics(
    questions: list[dict],
    study_state: dict,
    explanations: dict[str, dict],
    section_names: list[str],
    now: datetime | None = None,
) -> dict:
    """Compute comprehensive readiness, domain, momentum, and blind-spot metrics for `section_names`."""
    target = set(section_names)
    scoped_questions = [q for q in questions if q.get("section_name") in target]
    scoped_by_id = {q["question_id"]: q for q in scoped_questions}
    scoped_qids = set(scoped_by_id)

    all_attempts = study_state.get("attempts") or {}
    scoped_attempts = {qid: rec for qid, rec in all_attempts.items() if qid in scoped_qids}
    # Include unanswered questions already answered in an active/unsubmitted practice exam
    exam_answers = ((study_state.get("exam_session") or {}).get("answers") or {})
    for qid, picked in exam_answers.items():
        if not picked or qid not in scoped_by_id or qid in scoped_attempts:
            continue
        q = scoped_by_id[qid]
        scoped_attempts[qid] = {
            "selected": list(picked),
            "correct": storage.is_selection_correct(q, list(picked)),
            "section_name": q.get("section_name", ""),
        }
    scoped_log = [e for e in (study_state.get("attempt_log") or []) if e.get("question_id") in scoped_qids]

    total_questions = len(scoped_questions)
    answered_count = len(scoped_attempts)
    correct_count = sum(1 for r in scoped_attempts.values() if r.get("correct"))
    wrong_count = answered_count - correct_count
    overall_pct = round(correct_count * 100 / answered_count, 1) if answered_count else None
    coverage_pct = round(answered_count * 100 / total_questions, 1) if total_questions else 0.0

    last_10 = scoped_log[-10:]
    last_25 = scoped_log[-25:]
    last_10_pct = round(sum(1 for e in last_10 if e.get("correct")) * 100 / len(last_10), 1) if last_10 else None
    last_25_pct = round(sum(1 for e in last_25 if e.get("correct")) * 100 / len(last_25), 1) if last_25 else None

    cur_streak, best_streak = compute_streaks(scoped_log)
    domain_rows = compute_domain_breakdown(scoped_questions, scoped_attempts, section_names)

    # Weighted exam readiness estimate (only from calibrated domains with >= MIN_DOMAIN_SAMPLES, or weighted if any)
    weighted_rows = [r for r in domain_rows if r["weight"] > 0 and r["calibrated"]]
    if weighted_rows:
        w_sum = sum(r["weight"] for r in weighted_rows)
        readiness_pct = round(sum(r["weight"] * r["accuracy"] for r in weighted_rows) * 100 / w_sum, 1)
        readiness_basis = f"{len(weighted_rows)} of {sum(1 for r in domain_rows if r['weight'] > 0)} weighted domains calibrated ({MIN_DOMAIN_SAMPLES}+ answers)"
    elif answered_count >= MIN_DOMAIN_SAMPLES:
        readiness_pct = overall_pct
        readiness_basis = "Unweighted overall accuracy (answer 3+ per domain for weighted estimate)"
    else:
        readiness_pct = None
        readiness_basis = f"Answer at least {MIN_DOMAIN_SAMPLES} questions to estimate exam readiness"

    focus_next = max(domain_rows, key=lambda r: r["priority_score"]) if domain_rows else None

    # Activity velocity (today / last 7 days)
    ref = now or datetime.now(timezone.utc)
    today_date = ref.date()
    week_cutoff = today_date - timedelta(days=6)
    answered_today = 0
    answered_7d = 0
    active_days = set()
    for entry in scoped_log:
        dt = _parse_iso_date(entry.get("at", ""))
        if dt is None:
            continue
        d = dt.date()
        active_days.add(d)
        if d == today_date:
            answered_today += 1
        if d >= week_cutoff:
            answered_7d += 1

    # Cheat sheet, bookmarks, notes, SRS due queue & explanation coverage
    scoped_cards = [c for c in (study_state.get("cheat_sheets") or []) if c.get("section_name") in target]
    mastered_cards = sum(1 for c in scoped_cards if c.get("mastered"))
    wrong_qids = {qid for qid, rec in scoped_attempts.items() if not rec.get("correct")}
    wrong_with_expl = sum(1 for qid in wrong_qids if qid in explanations)
    due_qids = storage.get_srs_due_qids(study_state, now=ref) & scoped_qids
    bookmarked_qids = set(study_state.get("bookmarks") or []) & scoped_qids
    notes_qids = set(study_state.get("notes") or {}) & scoped_qids

    # Practice exam history for selected sections
    scoped_exams = [
        h for h in (study_state.get("exam_history") or [])
        if set(h.get("sections") or []) & target
    ]

    return {
        "total_questions": total_questions,
        "answered_count": answered_count,
        "correct_count": correct_count,
        "wrong_count": wrong_count,
        "overall_pct": overall_pct,
        "coverage_pct": coverage_pct,
        "last_10_pct": last_10_pct,
        "last_25_pct": last_25_pct,
        "readiness_pct": readiness_pct,
        "readiness_delta": round(readiness_pct - PASS_BENCHMARK_PCT, 1) if readiness_pct is not None else None,
        "readiness_basis": readiness_basis,
        "focus_next": focus_next,
        "current_streak": cur_streak,
        "best_streak": best_streak,
        "recovered_count": compute_recovery_count(scoped_log),
        "answered_today": answered_today,
        "answered_7d": answered_7d,
        "active_days": len(active_days),
        "domain_rows": domain_rows,
        "choice_type_stats": compute_choice_type_stats(scoped_questions, scoped_attempts),
        "weak_tags": compute_weak_tags(scoped_questions, scoped_attempts),
        "rolling_series": compute_rolling_accuracy(scoped_log, window=10),
        "daily_activity": compute_daily_activity(scoped_log, now=ref, days=14),
        "cheat_cards_total": len(scoped_cards),
        "cheat_cards_mastered": mastered_cards,
        "wrong_with_expl": wrong_with_expl,
        "due_count": len(due_qids),
        "bookmarked_count": len(bookmarked_qids),
        "notes_count": len(notes_qids),
        "scoped_exams": scoped_exams,
    }
