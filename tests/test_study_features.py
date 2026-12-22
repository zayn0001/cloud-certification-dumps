"""Unit and Streamlit AppTest coverage for progress persistence, cheat sheets, and practice exam mode."""

import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import analytics
import explainer
import practice_exam
import storage


class FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


SAMPLE_PMLE = [
    {
        "question_id": f"gcp-pmle-t{i:02d}",
        "prompt": f"PMLE question {i}",
        "answers": [
            {"text": "Wrong", "isCorrect": False, "explanation": ""},
            {"text": "Right", "isCorrect": True, "explanation": "Because right."},
        ],
        "tags": [tag],
        "question_choice_type": "multiple_choice",
        "section_name": "Google Cloud Professional ML Engineer",
        "bloom_level": "",
        "idea_text": "",
    }
    for i, tag in enumerate(
        [
            "architecting_low-code_ai_solutions",
            "architecting_low_code_ai_solutions",
            "collaborating_within_and_across_teams_to_manage_data_and_models",
            "collaborating_within_and_across_teams_to_manage_data_and_models",
            "scaling_prototypes_into_ml_models",
            "scaling_prototypes_into_ml_models",
            "serving_and_scaling_models",
            "serving_and_scaling_models",
            "automating_and_orchestrating_ml_pipelines",
            "automating_and_orchestrating_ml_pipelines",
            "monitoring_ai_solutions",
            "monitoring_ai_solutions",
        ],
        start=1,
    )
]


class TestStudyStatePersistence(unittest.TestCase):
    def test_record_reset_and_cheat_sheet_roundtrip_stays_browser_local_only(self):
        q1 = SAMPLE_PMLE[0]
        q2 = {**SAMPLE_PMLE[1], "question_id": "gcp-ace-t01", "section_name": "Google Cloud Associate Cloud Engineer"}

        with mock.patch.object(storage, "is_configured", return_value=True), mock.patch(
            "urllib.request.urlopen", side_effect=AssertionError("User study_state must not hit remote Supabase")
        ):
            s = storage.default_study_state()
            s = storage.record_attempt(q1, ["Wrong"], False, local_state=s)
            s = storage.record_attempt(q2, ["Right"], True, local_state=s)
            self.assertEqual(len(s["attempts"]), 2)
            self.assertEqual(len(s["attempt_log"]), 2)

            # Browser localStorage serialization roundtrip
            raw_json = storage.build_study_state_json(s)
            restored = storage.parse_study_state_json(raw_json)
            self.assertEqual(restored["attempts"], s["attempts"])

            # Reset only PMLE to 0, keep ACE
            s = storage.reset_progress(["Google Cloud Professional ML Engineer"], local_state=s)
            self.assertNotIn(q1["question_id"], s["attempts"])
            self.assertIn(q2["question_id"], s["attempts"])

            # Add, toggle mastery, and delete cheat card
            cards = [{
                "card_id": "cs-1",
                "section_name": q1["section_name"],
                "topic": "BigQuery ML",
                "front": "Trap",
                "back": "Rule",
                "keywords": ["ML.PREDICT"],
                "question_ids": [q1["question_id"]],
                "source": "missed_questions",
                "model": "gemini-3.5-flash-lite",
                "mastered": False,
                "created_at": "2026-12-15T00:00:00Z",
            }]
            s = storage.add_cheat_sheet_cards(cards, local_state=s)
            self.assertEqual(len(s["cheat_sheets"]), 1)
            s = storage.toggle_cheat_card_mastered("cs-1", local_state=s)
            self.assertTrue(s["cheat_sheets"][0]["mastered"])
            s = storage.delete_cheat_card("cs-1", local_state=s)
            self.assertEqual(s["cheat_sheets"], [])

            # Reset all progress to 0
            s = storage.reset_progress(None, local_state=s)
            self.assertEqual(s["attempts"], {})
            self.assertEqual(s["attempt_log"], [])


class TestCheatSheetExplainer(unittest.TestCase):
    def test_generate_cheat_sheet_parses_fenced_json_and_filters_qids(self):
        q_by_id = {q["question_id"]: q for q in SAMPLE_PMLE}
        fake_json = json.dumps([
            {
                "topic": "Low-Code AI",
                "front": "Confusing AutoML with BigQuery ML",
                "back": "Use BigQuery ML when data is in BigQuery and SQL is required.",
                "keywords": ["BQML", "SQL"],
                "question_ids": [SAMPLE_PMLE[0]["question_id"], "nonexistent-id"],
            }
        ])
        payload = {"candidates": [{"content": {"parts": [{"text": f"```json\n{fake_json}\n```"}]}}]}
        with mock.patch.object(
            explainer, "get_setting", side_effect=lambda k, d="": "fake-key" if k == "GEMINI_API_KEY" else "gemini-3.5-flash-lite"
        ), mock.patch("urllib.request.urlopen", return_value=FakeResponse(json.dumps(payload).encode("utf-8"))):
            cards, model_used = explainer.generate_cheat_sheet(
                ["Google Cloud Professional ML Engineer"],
                SAMPLE_PMLE[:2],
                q_by_id,
                mode="missed_questions",
                count=5,
            )
        self.assertEqual(model_used, "gemini-3.5-flash-lite")
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["question_ids"], [SAMPLE_PMLE[0]["question_id"]])
        self.assertFalse(cards[0]["mastered"])


class TestPracticeExamLogic(unittest.TestCase):
    def test_weighted_plan_draw_and_score(self):
        plan = practice_exam.build_exam_plan(SAMPLE_PMLE, ["Google Cloud Professional ML Engineer"], 12)
        self.assertEqual(sum(r["target"] for r in plan), 12)
        self.assertEqual(len(plan), 6)

        attempts = {SAMPLE_PMLE[0]["question_id"]: {"selected": ["Right"], "correct": True}}
        drawn = practice_exam.draw_exam_questions(
            SAMPLE_PMLE,
            ["Google Cloud Professional ML Engineer"],
            total_n=6,
            prioritize_unseen_or_wrong=True,
            attempts=attempts,
            seed=7,
        )
        self.assertEqual(len(drawn), 6)
        self.assertEqual(len({q["question_id"] for q in drawn}), 6)

        session = practice_exam.create_exam_session(
            SAMPLE_PMLE,
            ["Google Cloud Professional ML Engineer"],
            total_n=4,
            duration_min=10,
            now_ts=1000.0,
            seed=1,
        )
        q_by_id = {q["question_id"]: q for q in SAMPLE_PMLE}
        qids = session["question_ids"]
        session["answers"] = {qids[0]: ["Right"], qids[1]: ["Wrong"]}
        updated, hist, answered_recs = practice_exam.score_exam(session, q_by_id, now_ts=1120.0)
        self.assertEqual(updated["result"]["correct"], 1)
        self.assertEqual(updated["result"]["total"], 4)
        self.assertEqual(updated["result"]["pct"], 25)
        self.assertEqual(hist["minutes_used"], 2)
        self.assertEqual(len(answered_recs), 2)

    def test_draw_uses_unanswered_before_answered(self):
        section = "Google Cloud Professional ML Engineer"
        pool = [q for q in SAMPLE_PMLE if q.get("section_name") == section]
        n = max(1, len(pool) // 2)
        # Mark everything answered except n questions, all skewed into whatever domains they fall in.
        unanswered_ids = {q["question_id"] for q in pool[-n:]}
        attempts = {
            q["question_id"]: {"selected": ["Right"], "correct": i % 2 == 0}
            for i, q in enumerate(pool) if q["question_id"] not in unanswered_ids
        }
        for seed in range(10):
            drawn = practice_exam.draw_exam_questions(pool, [section], total_n=n, attempts=attempts, seed=seed)
            self.assertEqual({q["question_id"] for q in drawn}, unanswered_ids)

        # Asking for more than the unanswered count: all unanswered included, rest answered.
        drawn = practice_exam.draw_exam_questions(pool, [section], total_n=n + 1, attempts=attempts, seed=3)
        ids = {q["question_id"] for q in drawn}
        self.assertEqual(len(ids), n + 1)
        self.assertTrue(unanswered_ids <= ids)


try:
    from streamlit.testing.v1 import AppTest

    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False


@unittest.skipUnless(HAS_STREAMLIT, "streamlit not installed in this Python environment")
class TestNewStreamlitFlows(unittest.TestCase):
    def test_practice_exam_cheat_sheets_and_restart_progress(self):
        browser_ls = {"raw": "{}"}

        def fake_cheat_sheet(section_names, source_qs, q_by_id, mode="missed_questions", count=10, model=None):
            qid = source_qs[0]["question_id"]
            return ([{
                "card_id": "cs-mock1",
                "section_name": source_qs[0]["section_name"],
                "topic": "Mock Topic",
                "front": "Mock Trap Front",
                "back": "Mock Rule Back",
                "keywords": ["Vertex AI"],
                "question_ids": [qid],
                "source": mode,
                "model": "gemini-3.5-flash-lite",
                "mastered": False,
                "created_at": "2026-12-15T00:00:00Z",
            }], "gemini-3.5-flash-lite")

        import streamlit as st
        from types import SimpleNamespace

        queued_fc_action = {}

        def comp_factory(name, **comp_kwargs):
            def mount(**call_kwargs):
                data = call_kwargs.get("data") or {}
                if name == "flashcard_question_bridge":
                    return SimpleNamespace(prefetch=None, action=queued_fc_action.pop("action", None))
                if name == "study_state_local_storage":
                    if isinstance(data.get("write"), str):
                        browser_ls["raw"] = data["write"]
                    return SimpleNamespace(state=browser_ls["raw"])
                return SimpleNamespace(prefs=None)

            return mount

        st.cache_resource.clear()
        try:
            with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
                storage, "load_explanations", return_value={}
            ), mock.patch.object(
                storage,
                "_write_json_object",
                side_effect=AssertionError("Per-user study_state must not write to Supabase"),
            ), mock.patch.object(
                explainer, "generate_explanation", return_value=("Mock expl", "gemini-3.5-flash-lite")
            ), mock.patch.object(
                explainer, "generate_cheat_sheet", side_effect=fake_cheat_sheet
            ), mock.patch(
                "streamlit.components.v2.component", side_effect=comp_factory
            ):
                at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=20)
                at.run()
                self.assertFalse(at.exception)

                # 1. Answer 1 question on Flashcards and verify persisted to browser localStorage
                q1 = at.session_state.order[0]
                choices = [a["text"] for a in q1["answers"] if a["isCorrect"]]
                queued_fc_action["action"] = {
                    "id": "study-act-1",
                    "type": "check",
                    "qid": q1["question_id"],
                    "selected": choices,
                }
                at.run()
                persisted = storage.parse_study_state_json(browser_ls["raw"])
                self.assertIn(q1["question_id"], persisted["attempts"])

                # 2. Switch to Cheat Sheets -> Generate card -> Flip -> Mark mastered
                at.segmented_control[0].set_value("Cheat Sheets").run()
                self.assertFalse(at.exception)
                [b for b in at.button if "Generate Cheat Sheet Cards" in b.label][0].click().run()
                self.assertFalse(at.exception)
                persisted = storage.parse_study_state_json(browser_ls["raw"])
                self.assertEqual(len(persisted["cheat_sheets"]), 1)
                [b for b in at.button if "Flip Card" in b.label][0].click().run()
                self.assertTrue(any("Mock Rule Back" in m.value for m in at.markdown))
                [b for b in at.button if "Mark mastered" in b.label][0].click().run()
                persisted = storage.parse_study_state_json(browser_ls["raw"])
                self.assertTrue(persisted["cheat_sheets"][0]["mastered"])

                # 3. Switch to Practice Exam -> Start Quick Sprint -> Submit -> Confirm
                at.segmented_control[0].set_value("Practice Exam").run()
                self.assertFalse(at.exception)
                [r for r in at.radio if r.label == "Length"][0].set_value("Quick Sprint (10 questions · 25 min)").run()
                [b for b in at.button if "Start Practice Exam" in b.label][0].click().run()
                self.assertFalse(at.exception)
                persisted = storage.parse_study_state_json(browser_ls["raw"])
                self.assertIsNotNone(persisted["exam_session"])
                self.assertEqual(len(persisted["exam_session"]["question_ids"]), 10)
                [b for b in at.button if "Submit exam" in b.label][0].click().run()
                [b for b in at.button if b.label == "Confirm"][0].click().run()
                self.assertFalse(at.exception)
                persisted = storage.parse_study_state_json(browser_ls["raw"])
                self.assertEqual(len(persisted["exam_history"]), 1)

                # 4. Back to Flashcards -> Restart progress to 0
                at.segmented_control[0].set_value("Flashcards").run()
                self.assertFalse(at.exception)
                [b for b in at.sidebar.button if "Restart progress to 0" in b.label][0].click().run()
                [b for b in at.sidebar.button if "All exams" in b.label][0].click().run()
                self.assertFalse(at.exception)
                persisted = storage.parse_study_state_json(browser_ls["raw"])
                self.assertEqual(persisted["attempts"], {})
                self.assertEqual(persisted["attempt_log"], [])
        finally:
            st.cache_resource.clear()

    def test_answer_correction_from_explanation_updates_permanently_and_regrades(self):
        browser_ls = {"raw": "{}"}
        remote_expl = {}

        def fake_load_expl():
            return json.loads(json.dumps(remote_expl))

        def fake_save_expl(q, text, model, trigger):
            remote_expl[q["question_id"]] = storage.build_record(q, text, model, trigger, existing=remote_expl.get(q["question_id"]))
            return json.loads(json.dumps(remote_expl))

        def fake_update_expl(q, corrected_texts):
            qid = q["question_id"]
            if qid in remote_expl:
                remote_expl[qid]["correct_answers"] = list(corrected_texts)
            return json.loads(json.dumps(remote_expl))

        def fake_gen_expl(q):
            # Pick the first option currently marked incorrect as the real answer
            wrong_idx = next(idx for idx, a in enumerate(q["answers"], start=1) if not a["isCorrect"])
            return (
                f"Actually option {wrong_idx} is the correct answer, not the marked one.\n\nCORRECTED_ANSWERS: [{wrong_idx}]",
                "gemini-3.5-flash-lite",
            )

        import streamlit as st
        from types import SimpleNamespace

        queued_fc_action = {}

        def comp_factory(name, **comp_kwargs):
            def mount(**call_kwargs):
                data = call_kwargs.get("data") or {}
                if name == "flashcard_question_bridge":
                    return SimpleNamespace(prefetch=None, action=queued_fc_action.pop("action", None))
                if name == "study_state_local_storage":
                    if isinstance(data.get("write"), str):
                        browser_ls["raw"] = data["write"]
                    return SimpleNamespace(state=browser_ls["raw"])
                return SimpleNamespace(prefs=None)

            return mount

        st.cache_resource.clear()
        try:
            with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
                storage, "load_explanations", side_effect=fake_load_expl
            ), mock.patch.object(
                storage, "save_explanation", side_effect=fake_save_expl
            ), mock.patch.object(
                storage, "update_explanation_answers", side_effect=fake_update_expl
            ), mock.patch.object(
                storage, "apply_answer_override_to_files", return_value=False
            ), mock.patch.object(
                explainer, "generate_explanation", side_effect=fake_gen_expl
            ), mock.patch(
                "streamlit.components.v2.component", side_effect=comp_factory
            ):
                at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=20)
                at.run()
                at.sidebar.text_input[0].set_value("77").run()
                # Ensure we pick a single-choice question so picking 1 wrong option matches the 1 corrected option
                idx_single = next(
                    idx for idx, item in enumerate(at.session_state.order)
                    if sum(1 for a in item["answers"] if a["isCorrect"]) == 1
                )
                at.sidebar.number_input[0].set_value(idx_single + 1).run()
                at.sidebar.button[0].click().run()
                q = at.session_state.order[at.session_state.index]
                qid = q["question_id"]
                wrong_choice = next(a["text"] for a in q["answers"] if not a["isCorrect"])
                queued_fc_action["action"] = {
                    "id": "override-act-1",
                    "type": "check",
                    "qid": qid,
                    "selected": [wrong_choice],
                }
                at.run()
                jobs = at.session_state["bg_explanation_jobs"] if "bg_explanation_jobs" in at.session_state else {}
                if qid in jobs:
                    jobs[qid]["thread"].join(timeout=5)
                    at.run()

                self.assertFalse(at.exception)
                persisted = storage.parse_study_state_json(browser_ls["raw"])
                self.assertIn(qid, persisted["answer_overrides"])
                self.assertEqual(persisted["answer_overrides"][qid]["correct_texts"], [wrong_choice])
                self.assertTrue(persisted["attempts"][qid]["correct"])
                self.assertNotIn("CORRECTED_ANSWERS", remote_expl[qid]["explanation"])
                self.assertEqual(remote_expl[qid]["correct_answers"], [wrong_choice])
                self.assertTrue(any("Answer key updated permanently" in i.value for i in at.info))
        finally:
            st.cache_resource.clear()


class TestAnswerOverrideHelpers(unittest.TestCase):
    def test_extract_and_persist_override_to_temp_file_and_revert(self):
        q = json.loads(json.dumps(SAMPLE_PMLE[0]))
        clean, corrected = explainer.extract_corrected_answers(
            q,
            "Dataset answer is wrong.\n\nCORRECTED_ANSWERS: [1]",
        )
        self.assertEqual(clean, "Dataset answer is wrong.")
        self.assertEqual(corrected, ["Wrong"])

        self.assertTrue(explainer.explanation_contradicts_answer("The dataset's marked answer is incorrect; option 1 is right."))
        self.assertFalse(explainer.explanation_contradicts_answer("Option 2 is correct because BigQuery ML uses SQL."))

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(storage, "is_configured", return_value=False):
            data_dir = Path(tmp)
            q_file = data_dir / "gcp-pmle.json"
            q_file.write_text(json.dumps([q], indent=2), encoding="utf-8")

            state = storage.record_attempt(q, ["Wrong"], False)
            self.assertFalse(state["attempts"][q["question_id"]]["correct"])

            state = storage.save_answer_override(q, ["Wrong"], model="gemini-test", data_dir=data_dir, local_state=state)
            self.assertTrue(state["attempts"][q["question_id"]]["correct"])
            disk_q = json.loads(q_file.read_text(encoding="utf-8"))[0]
            self.assertTrue(next(a["isCorrect"] for a in disk_q["answers"] if a["text"] == "Wrong"))
            self.assertFalse(next(a["isCorrect"] for a in disk_q["answers"] if a["text"] == "Right"))

            state = storage.revert_answer_override(disk_q, data_dir=data_dir, local_state=state)
            self.assertNotIn(q["question_id"], state["answer_overrides"])
            self.assertFalse(state["attempts"][q["question_id"]]["correct"])
            reverted_q = json.loads(q_file.read_text(encoding="utf-8"))[0]
            self.assertTrue(next(a["isCorrect"] for a in reverted_q["answers"] if a["text"] == "Right"))


class TestAnalyticsMetrics(unittest.TestCase):
    def test_domain_readiness_streaks_recovery_and_choice_types(self):
        from datetime import datetime, timezone

        now = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
        qs = [dict(q, tags=list(q["tags"]) + ["bigquery_ml"]) for q in SAMPLE_PMLE]
        qs[1]["question_choice_type"] = "multiple_select"

        attempts = {
            qs[0]["question_id"]: {"selected": ["Right"], "correct": True, "updated_at": "2026-12-15T10:00:00Z"},
            qs[1]["question_id"]: {"selected": ["Wrong"], "correct": False, "updated_at": "2026-12-15T10:01:00Z"},
            qs[4]["question_id"]: {"selected": ["Right"], "correct": True, "updated_at": "2026-12-15T10:02:00Z"},
            qs[5]["question_id"]: {"selected": ["Right"], "correct": True, "updated_at": "2026-12-15T10:03:00Z"},
        }
        attempt_log = [
            {"question_id": qs[0]["question_id"], "correct": False, "at": "2026-12-14T10:00:00Z"},
            {"question_id": qs[0]["question_id"], "correct": True, "at": "2026-12-15T10:00:00Z"},  # recovered
            {"question_id": qs[1]["question_id"], "correct": False, "at": "2026-12-15T10:01:00Z"},
            {"question_id": qs[4]["question_id"], "correct": True, "at": "2026-12-15T10:02:00Z"},
            {"question_id": qs[5]["question_id"], "correct": True, "at": "2026-12-15T10:03:00Z"},
        ]
        state = {
            "attempts": attempts,
            "attempt_log": attempt_log,
            "cheat_sheets": [{"card_id": "c1", "section_name": "Google Cloud Professional ML Engineer", "mastered": True}],
            "exam_history": [],
        }
        res = analytics.compute_exam_analytics(qs, state, {}, ["Google Cloud Professional ML Engineer"], now=now)
        self.assertEqual(res["answered_count"], 4)
        self.assertEqual(res["correct_count"], 3)
        self.assertEqual(res["wrong_count"], 1)
        self.assertEqual(res["overall_pct"], 75.0)
        self.assertEqual(res["current_streak"], 2)
        self.assertEqual(res["best_streak"], 2)
        self.assertEqual(res["recovered_count"], 1)
        self.assertEqual(res["answered_today"], 4)
        self.assertEqual(res["answered_7d"], 5)
        self.assertEqual(res["active_days"], 2)
        self.assertEqual(res["cheat_cards_mastered"], 1)
        self.assertEqual(res["choice_type_stats"]["multiple_choice"]["accuracy_pct"], 100.0)
        self.assertEqual(res["choice_type_stats"]["multiple_select"]["accuracy_pct"], 0.0)
        self.assertTrue(any(t["tag"] == "bigquery_ml" for t in res["weak_tags"]))
        self.assertIsNotNone(res["focus_next"])

    def test_analytics_tab_renders_in_apptest(self):
        with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
            storage, "load_explanations", return_value={}
        ):
            at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=45)
            at.run()
            at.segmented_control[0].set_value("Analytics").run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Performance & Exam Readiness" in s.value for s in at.subheader))


class TestGeminiModelFallback(unittest.TestCase):
    def test_falls_back_in_order_on_high_demand_and_rate_limit(self):
        called_models = []

        def fake_urlopen(req, timeout=45):
            # Extract model name from .../models/<model>:generateContent
            model_part = req.full_url.split("/models/")[1].split(":generateContent")[0]
            called_models.append(model_part)
            if len(called_models) == 1:
                raise urllib.error.HTTPError(
                    url=req.full_url,
                    code=503,
                    msg="Service Unavailable",
                    hdrs=None,
                    fp=io.BytesIO(b'{"error":{"message":"This model is currently experiencing high demand."}}'),
                )
            if len(called_models) == 2:
                raise urllib.error.HTTPError(
                    url=req.full_url,
                    code=429,
                    msg="Too Many Requests",
                    hdrs=None,
                    fp=io.BytesIO(b'{"error":{"message":"Quota exceeded."}}'),
                )
            payload = {"candidates": [{"content": {"parts": [{"text": "Fallback worked."}]}}]}
            return FakeResponse(json.dumps(payload).encode("utf-8"))

        def fake_setting(name, default=""):
            if name == "GEMINI_API_KEY":
                return "fake-key"
            if name == "GEMINI_MODEL":
                return "m1"
            if name == "GEMINI_FALLBACK_MODELS":
                return "m1, m2, m3"
            return default

        with mock.patch.object(explainer, "get_setting", side_effect=fake_setting), mock.patch(
            "urllib.request.urlopen", side_effect=fake_urlopen
        ):
            text, model_used = explainer.generate_explanation(SAMPLE_PMLE[0])
        self.assertEqual(called_models, ["m1", "m2", "m3"])
        self.assertEqual(model_used, "m3")
        self.assertEqual(text, "Fallback worked.")

    def test_auth_error_does_not_try_fallback_models(self):
        called_models = []

        def fake_urlopen(req, timeout=45):
            called_models.append(req.full_url)
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=401,
                msg="Unauthorized",
                hdrs=None,
                fp=io.BytesIO(b'{"error":{"message":"API key not valid."}}'),
            )

        with mock.patch.object(
            explainer, "get_setting", side_effect=lambda k, d="": "bad-key" if k == "GEMINI_API_KEY" else d
        ), mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with self.assertRaises(RuntimeError) as ctx:
                explainer.generate_explanation(SAMPLE_PMLE[0])
        self.assertEqual(len(called_models), 1)
        self.assertIn("401", str(ctx.exception))


class TestSidebarLocalStoragePrefs(unittest.TestCase):
    def test_parse_and_build_sidebar_prefs_sanitizes_values(self):
        valid_secs = ["Exam A", "Exam B"]
        raw = storage.build_sidebar_prefs(["Exam B"], "seed-99", "Wrong", question_number=17)
        parsed = storage.parse_sidebar_prefs(raw, valid_secs)
        self.assertEqual(
            parsed,
            {"selected_sections": ["Exam B"], "seed": "seed-99", "status_filter": "Wrong", "question_number": 17},
        )

        bad = json.dumps({
            "selected_sections": ["Unknown", "Exam A"],
            "seed": 123,
            "status_filter": "Bogus",
            "question_number": 0,
        })
        sanitized = storage.parse_sidebar_prefs(bad, valid_secs)
        self.assertEqual(sanitized, {"selected_sections": ["Exam A"]})
        self.assertEqual(storage.parse_sidebar_prefs("not-json", valid_secs), {})

    def test_sidebar_prefs_hydrates_from_local_storage_and_writes_back(self):
        calls = []

        class FakeResult:
            def __init__(self, prefs):
                self.prefs = prefs

        saved_json = json.dumps({
            "selected_sections": ["Google Cloud Professional ML Engineer"],
            "seed": "saved-seed",
            "status_filter": "Unanswered",
            "question_number": 12,
        })

        from types import SimpleNamespace

        def comp_factory(name, **comp_kwargs):
            def mount(**kwargs):
                if name == "sidebar_local_storage":
                    calls.append(kwargs["data"])
                    return FakeResult(saved_json if len(calls) == 1 else saved_json)
                return SimpleNamespace(prefetch=None, action=None)

            return mount

        remote_state = storage.default_study_state()
        import streamlit as st

        st.cache_resource.clear()
        try:
            with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
                storage, "load_explanations", return_value={}
            ), mock.patch.object(
                storage, "load_study_state", side_effect=lambda: storage.normalize_study_state(remote_state)
            ), mock.patch.object(
                storage, "_write_json_object", side_effect=lambda f, d: remote_state.update(d)
            ), mock.patch("streamlit.components.v2.component", side_effect=comp_factory):
                at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=20)
                at.run()
                self.assertFalse(at.exception)
                self.assertEqual(at.sidebar.multiselect[0].value, ["Google Cloud Professional ML Engineer"])
                self.assertEqual(at.sidebar.text_input[0].value, "saved-seed")
                self.assertEqual(at.sidebar.selectbox[0].value, "Unanswered")
                self.assertEqual(at.session_state.index, 11)
                self.assertEqual(at.sidebar.number_input[0].value, 12)

                # User advances to next question -> write payload updates question_number to 13
                [b for b in at.button if "Next" in b.label][0].click().run()
                self.assertEqual(at.session_state.index, 12)
                self.assertEqual(json.loads(calls[-1]["write"])["question_number"], 13)

                # User updates shuffle seed -> resets to question 1 and persists updated seed
                at.sidebar.text_input[0].set_value("new-seed").run()
                self.assertFalse(at.exception)
                last_write = json.loads(calls[-1]["write"])
                self.assertEqual(last_write["seed"], "new-seed")
                self.assertEqual(last_write["selected_sections"], ["Google Cloud Professional ML Engineer"])
                self.assertEqual(last_write["status_filter"], "Unanswered")
                self.assertEqual(last_write["question_number"], 1)
        finally:
            st.cache_resource.clear()


class TestDomainClassification(unittest.TestCase):
    def test_classifies_az104_ace_and_untagged_pca_by_blueprint(self):
        az_q = {
            "question_id": "az-test-1",
            "prompt": "You configure an NSG and VNet peering with a private endpoint.",
            "answers": [{"text": "Update the subnet route table", "isCorrect": True}],
            "tags": ["az-104"],
            "section_name": "Azure Administrator (AZ-104)",
        }
        ace_q = {
            "question_id": "ace-test-1",
            "prompt": "You need to deploy a GKE cluster using kubectl and Cloud Build.",
            "answers": [{"text": "gcloud container clusters create", "isCorrect": True}],
            "tags": ["gcp_associate_cloud_engineer"],
            "section_name": "Google Cloud Associate Cloud Engineer",
        }
        pca_q = {
            "question_id": "pca-test-1",
            "prompt": "Configure VPC Service Controls with CMEK in KMS for HIPAA compliance.",
            "answers": [{"text": "Enable Organization Policy", "isCorrect": True}],
            "tags": ["examtopics"],
            "section_name": "Google Cloud Professional Cloud Architect",
        }
        self.assertEqual(practice_exam.question_domain_label(az_q), "4. Configure & manage networking")
        self.assertEqual(practice_exam.question_domain_label(ace_q), "3. Deploying & implementing solutions")
        self.assertEqual(practice_exam.question_domain_label(pca_q), "3. Designing for security and compliance")

        plan = practice_exam.build_exam_plan([az_q], ["Azure Administrator (AZ-104)"], 1)
        self.assertEqual(sum(r["target"] for r in plan), 1)
        self.assertEqual(plan[0]["label"], "4. Configure & manage networking")

    def test_official_exam_specs_match_real_exam_lengths(self):
        for exam_name in (
            "Azure Administrator (AZ-104)",
            "Google Cloud Associate Cloud Engineer",
            "Google Cloud Professional Cloud Architect",
            "Google Cloud Professional ML Engineer",
        ):
            spec = practice_exam.recommended_exam_spec([exam_name])
            self.assertEqual(spec["full_questions"], 60)
            self.assertEqual(spec["duration_min"], 120)
            self.assertEqual(spec["half_questions"], 30)

        clf_spec = practice_exam.recommended_exam_spec(["AWS Certified Cloud Practitioner (CLF-C02)"])
        self.assertEqual(clf_spec["full_questions"], 65)
        self.assertEqual(clf_spec["duration_min"], 90)
        self.assertEqual(clf_spec["half_questions"], 33)

    def test_aws_clf_c02_domain_classification_and_weighted_plan(self):
        untagged_billing = {
            "question_id": "aws-clf-u1",
            "prompt": "Which AWS tool compares the cost of running workloads with Cost Explorer and Budgets?",
            "answers": [{"text": "AWS Pricing Calculator", "isCorrect": True}],
            "tags": ["aws_clf_c02"],
            "section_name": "AWS Certified Cloud Practitioner (CLF-C02)",
        }
        self.assertEqual(
            practice_exam.question_domain_label(untagged_billing),
            "4. Billing, pricing & support",
        )

        data_dir = Path(__file__).resolve().parent.parent / "data"
        aws_qs = json.loads((data_dir / "aws-clf-c02.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(aws_qs), 1700)
        plan = practice_exam.build_exam_plan(aws_qs, ["AWS Certified Cloud Practitioner (CLF-C02)"], 65)
        self.assertEqual(sum(r["target"] for r in plan), 65)
        self.assertGreaterEqual(len([r for r in plan if r["weight"] > 0]), 4)

    def test_every_google_cloud_question_has_explicit_domain_tag(self):
        data_dir = Path(__file__).resolve().parent.parent / "data"
        for fname in ("gcp-ace.json", "gcp-pca.json", "gcp-pmle.json"):
            qs = json.loads((data_dir / fname).read_text(encoding="utf-8"))
            self.assertTrue(qs)
            section = qs[0]["section_name"]
            valid_slugs = {slug for slug, _, _ in practice_exam.EXAM_DOMAINS[section]}
            valid_labels = {label for _, label, _ in practice_exam.EXAM_DOMAINS[section]}
            for q in qs:
                slugs = {practice_exam._slug(t) for t in (q.get("tags") or [])}
                self.assertTrue(
                    slugs & valid_slugs,
                    f"{fname} question {q['question_id']} is missing an explicit domain tag: {q.get('tags')}",
                )
                self.assertIn(practice_exam.question_domain_label(q), valid_labels)


class TestSpacedRepetitionBookmarksAndNotes(unittest.TestCase):
    def test_srs_schedule_bookmarks_notes_and_reset_preservation(self):
        from datetime import datetime, timedelta, timezone

        t0 = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)
        rec = storage.compute_next_srs(None, quality=3, now=t0, section_name="Azure Administrator (AZ-104)")
        self.assertEqual(rec["reps"], 1)
        self.assertEqual(rec["interval"], 1.0)
        self.assertFalse(storage.is_srs_due(rec, now=t0 + timedelta(hours=12)))
        self.assertTrue(storage.is_srs_due(rec, now=t0 + timedelta(days=2)))

        rec_again = storage.compute_next_srs(rec, quality=1, now=t0 + timedelta(days=2))
        self.assertEqual(rec_again["interval"], 0.0)
        self.assertEqual(rec_again["lapses"], 1)
        self.assertTrue(storage.is_srs_due(rec_again, now=t0 + timedelta(days=2)))

        q = SAMPLE_PMLE[0]
        state = storage.default_study_state()
        with mock.patch.object(storage, "is_configured", return_value=False):
            state = storage.toggle_bookmark(q["question_id"], local_state=state)
            self.assertIn(q["question_id"], state["bookmarks"])
            state = storage.save_note(q["question_id"], "Remember BQML syntax", local_state=state)
            self.assertEqual(state["notes"][q["question_id"]], "Remember BQML syntax")
            state = storage.record_attempt(q, ["Wrong"], False, local_state=state)
            self.assertIn(q["question_id"], storage.get_srs_due_qids(state))

            state = storage.rate_srs(q["question_id"], 4, q["section_name"], local_state=state)
            self.assertGreaterEqual(state["srs"][q["question_id"]]["interval"], 3.0)

            # Reset progress preserves bookmarks and notes while clearing attempts & srs
            state = storage.reset_progress(None, local_state=state)
        self.assertEqual(state["attempts"], {})
        self.assertEqual(state["srs"], {})
        self.assertIn(q["question_id"], state["bookmarks"])
        self.assertEqual(state["notes"][q["question_id"]], "Remember BQML syntax")


class TestFollowupAndExports(unittest.TestCase):
    def test_followup_qa_and_markdown_exporters(self):
        fake_payload = {
            "candidates": [{"content": {"parts": [{"text": "Dataflow is for streaming ETL."}]}}]
        }
        with mock.patch.object(
            explainer, "get_setting", side_effect=lambda k, d="": "fake-key" if k == "GEMINI_API_KEY" else "gemini-3.5-flash-lite"
        ), mock.patch("urllib.request.urlopen", return_value=FakeResponse(json.dumps(fake_payload).encode("utf-8"))):
            reply, model_used = explainer.ask_followup(SAMPLE_PMLE[0], "Archive is cheaper.", "Why not Dataflow?")
        self.assertEqual(model_used, "gemini-3.5-flash-lite")
        self.assertIn("streaming ETL", reply)

        expl_md = explainer.export_explanations_markdown([
            {"question_id": "gcp-ace-0001", "section_name": "ACE", "prompt": "Q?", "correct_answers": ["Archive"], "explanation": "Cheap."}
        ])
        self.assertIn("## gcp-ace-0001 — ACE", expl_md)
        self.assertIn("- Archive", expl_md)

        cs_md = explainer.export_cheat_sheets_markdown([
            {"section_name": "PMLE", "topic": "Serving", "front": "Low latency", "back": "Use Vertex endpoint", "keywords": ["endpoint"], "mastered": True}
        ])
        self.assertIn("## Serving (PMLE · Mastered)", cs_md)
        self.assertIn("Use Vertex endpoint", cs_md)


@unittest.skipUnless(HAS_STREAMLIT, "streamlit not installed in this Python environment")
class TestBookmarksNotesAndSearchFlow(unittest.TestCase):
    def test_bookmark_and_filter_flow_and_user_isolation(self):
        browser_a_ls = {"raw": "{}"}
        browser_b_ls = {"raw": "{}"}
        active_ls = [browser_a_ls]

        import streamlit as st
        from types import SimpleNamespace

        def comp_factory(name, **comp_kwargs):
            def mount(**call_kwargs):
                data = call_kwargs.get("data") or {}
                if name == "flashcard_question_bridge":
                    return SimpleNamespace(prefetch=None, action=None)
                if name == "exam_timer_bridge":
                    return SimpleNamespace(expired=None)
                if name == "study_state_local_storage":
                    if isinstance(data.get("write"), str):
                        active_ls[0]["raw"] = data["write"]
                    return SimpleNamespace(state=active_ls[0]["raw"])
                return SimpleNamespace(prefs=None)

            return mount

        st.cache_resource.clear()
        try:
            with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
                storage, "load_explanations", return_value={}
            ), mock.patch("streamlit.components.v2.component", side_effect=comp_factory):
                # User A bookmarks a card and answers a question -> saved strictly in browser A localStorage
                at_a = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=20)
                at_a.run()
                self.assertFalse(at_a.exception)

                q = at_a.session_state.order[at_a.session_state.index]
                qid = q["question_id"]
                [b for b in at_a.button if b.label == "Bookmark"][0].click().run()
                self.assertFalse(at_a.exception)
                persisted_a = storage.parse_study_state_json(browser_a_ls["raw"])
                self.assertIn(qid, persisted_a["bookmarks"])

                at_a.sidebar.selectbox[0].set_value("Bookmarked").run()
                self.assertFalse(at_a.exception)
                self.assertEqual(len(at_a.session_state.order), 1)
                self.assertEqual(at_a.session_state.order[0]["question_id"], qid)

                # User B opens app in another browser -> starts fresh with empty metrics & zero bookmarks
                active_ls[0] = browser_b_ls
                at_b = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=20)
                at_b.run()
                self.assertFalse(at_b.exception)
                self.assertEqual(at_b.session_state.study_state["bookmarks"], [])
                self.assertEqual(at_b.session_state.study_state["attempts"], {})
        finally:
            st.cache_resource.clear()

    def test_shared_explanations_visible_across_two_users_while_progress_is_isolated(self):
        browser_a_ls = {"raw": "{}"}
        browser_b_ls = {"raw": "{}"}
        active_ls = [browser_a_ls]
        shared_expl = {}
        queued_fc_action = {}

        def fake_load_expl():
            return json.loads(json.dumps(shared_expl))

        def fake_save_expl(q, text, model, trigger):
            shared_expl[q["question_id"]] = storage.build_record(
                q, text, model, trigger, existing=shared_expl.get(q["question_id"])
            )
            return json.loads(json.dumps(shared_expl))

        import streamlit as st
        from types import SimpleNamespace

        def comp_factory(name, **comp_kwargs):
            def mount(**call_kwargs):
                data = call_kwargs.get("data") or {}
                if name == "flashcard_question_bridge":
                    return SimpleNamespace(prefetch=None, action=queued_fc_action.pop("action", None))
                if name == "study_state_local_storage":
                    if isinstance(data.get("write"), str):
                        active_ls[0]["raw"] = data["write"]
                    return SimpleNamespace(state=active_ls[0]["raw"])
                return SimpleNamespace(prefs=None)

            return mount

        st.cache_resource.clear()
        storage.invalidate_explanations_cache()
        try:
            with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
                storage, "load_explanations", side_effect=fake_load_expl
            ), mock.patch.object(
                storage, "save_explanation", side_effect=fake_save_expl
            ), mock.patch.object(
                explainer, "generate_explanation", return_value=("Shared Gemini explanation.", "gemini-3.5-flash-lite")
            ) as gen_mock, mock.patch("streamlit.components.v2.component", side_effect=comp_factory):
                # User A answers wrong on one card -> creates shared explanation in Supabase
                at_a = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=20)
                at_a.run()
                at_a.sidebar.text_input[0].set_value("123").run()
                q1 = at_a.session_state.order[at_a.session_state.index]
                wrong_choice = next(a["text"] for a in q1["answers"] if not a["isCorrect"])
                queued_fc_action["action"] = {
                    "id": "shared-a-1",
                    "type": "check",
                    "qid": q1["question_id"],
                    "selected": [wrong_choice],
                }
                at_a.run()
                jobs_a = at_a.session_state["bg_explanation_jobs"] if "bg_explanation_jobs" in at_a.session_state else {}
                if q1["question_id"] in jobs_a:
                    jobs_a[q1["question_id"]]["thread"].join(timeout=5)
                    at_a.run()
                self.assertIn(q1["question_id"], shared_expl)
                self.assertEqual(gen_mock.call_count, 1)

                # User B opens app concurrently -> has 0 attempts, yet immediately sees & reuses User A's explanation!
                active_ls[0] = browser_b_ls
                at_b = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=20)
                at_b.run()
                at_b.sidebar.text_input[0].set_value("123").run()
                self.assertEqual(at_b.session_state.study_state["attempts"], {})
                self.assertIn(q1["question_id"], at_b.session_state.explanations)

                # User B also checks the same card wrong -> reuses User A's shared explanation (0 new Gemini calls!)
                queued_fc_action["action"] = {
                    "id": "shared-b-1",
                    "type": "check",
                    "qid": q1["question_id"],
                    "selected": [wrong_choice],
                }
                at_b.run()
                self.assertEqual(gen_mock.call_count, 1)
                self.assertTrue(any("Shared Gemini explanation." in m.value for m in at_b.markdown))

                at_b.segmented_control[0].set_value("Explanations").run()
                self.assertFalse(at_b.exception)
                self.assertTrue(any(q1["question_id"] in c.value for c in at_b.caption))
                self.assertTrue(any("Shared Gemini explanation." in m.value for m in at_b.markdown))
        finally:
            storage.invalidate_explanations_cache()
            st.cache_resource.clear()

    def test_in_progress_and_discarded_practice_exam_answers_count_toward_answered(self):
        browser_ls = {"raw": "{}"}

        import streamlit as st
        from types import SimpleNamespace

        def comp_factory(name, **comp_kwargs):
            def mount(**call_kwargs):
                data = call_kwargs.get("data") or {}
                if name == "study_state_local_storage":
                    if isinstance(data.get("write"), str):
                        browser_ls["raw"] = data["write"]
                    return SimpleNamespace(state=browser_ls["raw"])
                if name == "flashcard_question_bridge":
                    return SimpleNamespace(prefetch=None, action=None)
                if name == "exam_timer_bridge":
                    return SimpleNamespace(expired=None)
                return SimpleNamespace(prefs=None)

            return mount

        st.cache_resource.clear()
        try:
            with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
                storage, "load_explanations", return_value={}
            ), mock.patch("streamlit.components.v2.component", side_effect=comp_factory):
                at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=25)
                at.run()
                self.assertFalse(at.exception)

                # Start Quick Sprint practice exam on default exam track
                at.segmented_control[0].set_value("Practice Exam").run()
                [r for r in at.radio if r.label == "Length"][0].set_value("Quick Sprint (10 questions · 25 min)").run()
                [b for b in at.button if "Start Practice Exam" in b.label][0].click().run()
                self.assertFalse(at.exception)

                sess = at.session_state.study_state["exam_session"]
                answered_qid = sess["question_ids"][0]
                if at.radio:
                    # First question is single choice -> pick first option
                    pe_radio = [r for r in at.radio if r.label == "Your answer"][0]
                    pe_radio.set_value(pe_radio.options[0]).run()
                else:
                    # First question is multiple select -> check first option
                    at.checkbox[0].check().run()
                self.assertFalse(at.exception)

                # Immediately persisted to attempts while exam is still in progress
                persisted = storage.parse_study_state_json(browser_ls["raw"])
                self.assertIn(answered_qid, persisted["attempts"])

                # Switching back to Flashcards counts it in "X of Y answered" and excludes it from Unanswered
                at.segmented_control[0].set_value("Flashcards").run()
                self.assertFalse(at.exception)
                total_qs = len(at.session_state.order)
                self.assertTrue(any(c.value.startswith(f"1 of {total_qs} answered") for c in at.sidebar.caption))
                at.sidebar.selectbox[0].set_value("Unanswered").run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.session_state.order), total_qs - 1)
                self.assertNotIn(answered_qid, {q["question_id"] for q in at.session_state.order})

                # Discarding the active exam still preserves the answered question in progress
                at.segmented_control[0].set_value("Practice Exam").run()
                [b for b in at.button if "Abandon" in b.label][0].click().run()
                [b for b in at.button if b.label == "Discard"][0].click().run()
                self.assertFalse(at.exception)
                persisted = storage.parse_study_state_json(browser_ls["raw"])
                self.assertIsNone(persisted["exam_session"])
                self.assertIn(answered_qid, persisted["attempts"])
                self.assertEqual(len(persisted["attempt_log"]), 1)

                # Legacy localStorage state with un-synced exam_session answers hydrates & syncs cleanly
                q2 = at.session_state.order[0] if at.session_state.order[0]["question_id"] != answered_qid else at.session_state.order[1]
                unsynced_state = storage.default_study_state()
                unsynced_state["exam_session"] = {
                    "id": "exam-unsynced",
                    "sections": [q2["section_name"]],
                    "question_ids": [q2["question_id"]],
                    "answers": {q2["question_id"]: [q2["answers"][0]["text"]]},
                    "marked": [],
                    "index": 0,
                    "duration_min": 25,
                    "started_at": 1000.0,
                    "ends_at": 9999999999.0,
                    "submitted_at": None,
                    "auto_submitted": False,
                    "result": None,
                }
                browser_ls["raw"] = storage.build_study_state_json(unsynced_state)
                at2 = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=25)
                at2.run()
                self.assertFalse(at2.exception)
                hydrated_persisted = storage.parse_study_state_json(browser_ls["raw"])
                self.assertIn(q2["question_id"], hydrated_persisted["attempts"])
        finally:
            st.cache_resource.clear()


class TestPracticeExamSyncUnit(unittest.TestCase):
    def test_sync_apply_and_discard_preserve_unanswered_exam_answers(self):
        q_by_id = {q["question_id"]: q for q in SAMPLE_PMLE}
        q_prior, q_new, q_multi = SAMPLE_PMLE[0], SAMPLE_PMLE[1], SAMPLE_PMLE[2]

        state = storage.apply_attempt_to_state(storage.default_study_state(), q_prior, ["Right"], True)
        # In-progress exam answers an unanswered card, changes answer, clears, then re-answers
        state = storage.apply_exam_answer_to_state(state, q_new, ["Wrong"], "exam-live")
        self.assertIn(q_new["question_id"], state["attempts"])
        self.assertFalse(state["attempts"][q_new["question_id"]]["correct"])

        state = storage.apply_exam_answer_to_state(state, q_new, ["Right"], "exam-live")
        self.assertTrue(state["attempts"][q_new["question_id"]]["correct"])

        state = storage.apply_exam_answer_to_state(state, q_new, [], "exam-live")
        self.assertNotIn(q_new["question_id"], state["attempts"])

        # Re-answer and try to alter previously answered card mid-exam (should preserve prior attempt until submit)
        state = storage.apply_exam_answer_to_state(state, q_new, ["Right"], "exam-live")
        state = storage.apply_exam_answer_to_state(state, q_prior, ["Wrong"], "exam-live")
        self.assertTrue(state["attempts"][q_prior["question_id"]]["correct"])

        # Analytics directly merges unanswered exam_session["answers"] as well
        raw_state = storage.default_study_state()
        raw_state["exam_session"] = {
            "id": "exam-raw",
            "answers": {q_multi["question_id"]: ["Right"]},
            "submitted_at": None,
        }
        res = analytics.compute_exam_analytics(
            SAMPLE_PMLE, raw_state, {}, ["Google Cloud Professional ML Engineer"]
        )
        self.assertEqual(res["answered_count"], 1)
        self.assertEqual(res["correct_count"], 1)

        # Sync helper backfills missing answers once and is idempotent
        synced, changed = storage.sync_exam_answers_to_attempts(raw_state, q_by_id)
        self.assertTrue(changed)
        self.assertIn(q_multi["question_id"], synced["attempts"])
        _, changed_again = storage.sync_exam_answers_to_attempts(synced, q_by_id)
        self.assertFalse(changed_again)

        # Discard finalizes in-progress unanswered exam answers once without clobbering pre-existing ones
        state["exam_session"] = {
            "id": "exam-live",
            "answers": {q_new["question_id"]: ["Right"], q_prior["question_id"]: ["Wrong"]},
            "submitted_at": None,
        }
        with mock.patch.object(storage, "is_configured", return_value=False):
            discarded = storage.discard_exam_session(questions_by_id=q_by_id, local_state=state)
        self.assertIsNone(discarded["exam_session"])
        self.assertIn(q_new["question_id"], discarded["attempts"])
        self.assertNotIn("exam_id", discarded["attempts"][q_new["question_id"]])
        self.assertTrue(discarded["attempts"][q_prior["question_id"]]["correct"])
        self.assertEqual(len(discarded["attempt_log"]), 2)


class TestCloudUserSync(unittest.TestCase):
    def test_user_id_validation_paths_and_storage_roundtrip(self):
        self.assertEqual(storage.normalize_user_id("  Mishal_01  "), "mishal_01")
        self.assertEqual(storage.normalize_user_id(""), "")
        self.assertEqual(storage.user_study_state_filename("User-42"), "users/user-42.json")

        for bad in ("ab", "../secret", "foo/bar", "bad id", "-leading", "_leading", "x" * 65):
            with self.assertRaises(ValueError):
                storage.normalize_user_id(bad)

        raw_prefs = storage.build_sidebar_prefs(["Exam A"], "seed", "All", user_id="Mishal_01")
        self.assertEqual(storage.parse_sidebar_prefs(raw_prefs, ["Exam A"])["user_id"], "mishal_01")

        remote_files = {}

        def fake_write(filename, data):
            remote_files[filename] = json.loads(json.dumps(data))

        def fake_load(filename):
            return json.loads(json.dumps(remote_files.get(filename, {})))

        sample_state = storage.apply_attempt_to_state(storage.default_study_state(), SAMPLE_PMLE[0], ["Right"], True)
        with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
            storage, "_write_json_object", side_effect=fake_write
        ), mock.patch.object(storage, "_load_json_object", side_effect=fake_load):
            # Missing user file returns (default, False)
            missing_state, found = storage.load_user_study_state("ghost_user")
            self.assertFalse(found)
            self.assertEqual(missing_state["attempts"], {})

            # Save & load by userId stores strictly under users/<uid>.json
            storage.save_user_study_state("Mishal_01", sample_state)
            self.assertIn("users/mishal_01.json", remote_files)
            loaded, found = storage.load_user_study_state("mishal_01")
            self.assertTrue(found)
            self.assertEqual(loaded["attempts"], sample_state["attempts"])

            # Other userId stays isolated
            other, other_found = storage.load_user_study_state("alice_02")
            self.assertFalse(other_found)
            self.assertEqual(other["attempts"], {})

    @unittest.skipUnless(HAS_STREAMLIT, "streamlit not installed in this Python environment")
    def test_save_load_and_autosync_between_two_browsers_via_user_id(self):
        browser_a_ls = {"raw": "{}"}
        browser_b_ls = {"raw": "{}"}
        active_ls = [browser_a_ls]
        remote_files = {}

        def fake_write(filename, data):
            remote_files[filename] = json.loads(json.dumps(data))

        def fake_load(filename):
            return json.loads(json.dumps(remote_files.get(filename, {})))

        import streamlit as st
        from types import SimpleNamespace

        def comp_factory(name, **comp_kwargs):
            def mount(**call_kwargs):
                data = call_kwargs.get("data") or {}
                if name == "study_state_local_storage":
                    if isinstance(data.get("write"), str):
                        active_ls[0]["raw"] = data["write"]
                    return SimpleNamespace(state=active_ls[0]["raw"])
                if name == "flashcard_question_bridge":
                    return SimpleNamespace(prefetch=None, action=None)
                if name == "exam_timer_bridge":
                    return SimpleNamespace(expired=None)
                return SimpleNamespace(prefs=None)

            return mount

        st.cache_resource.clear()
        try:
            with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
                storage, "load_explanations", return_value={}
            ), mock.patch.object(
                storage, "_write_json_object", side_effect=fake_write
            ), mock.patch.object(
                storage, "_load_json_object", side_effect=fake_load
            ), mock.patch("streamlit.components.v2.component", side_effect=comp_factory):
                # Browser A bookmarks a card, enters User ID, and clicks Save
                at_a = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=25)
                at_a.run()
                self.assertFalse(at_a.exception)
                q1 = at_a.session_state.order[at_a.session_state.index]
                [b for b in at_a.button if b.label == "Bookmark"][0].click().run()
                uid_input_a = [ti for ti in at_a.sidebar.text_input if ti.label == "User ID"][0]
                uid_input_a.set_value("Mishal_Sync").run()
                [b for b in at_a.sidebar.button if b.label == "Save"][0].click().run()
                self.assertFalse(at_a.exception)
                self.assertIn("users/mishal_sync.json", remote_files)
                self.assertIn(q1["question_id"], remote_files["users/mishal_sync.json"]["bookmarks"])

                # Browser B starts empty, types same User ID -> must NOT overwrite remote file before Load
                active_ls[0] = browser_b_ls
                at_b = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=25)
                at_b.run()
                uid_input_b = [ti for ti in at_b.sidebar.text_input if ti.label == "User ID"][0]
                uid_input_b.set_value("mishal_sync").run()
                self.assertIn(q1["question_id"], remote_files["users/mishal_sync.json"]["bookmarks"])

                # Browser B clicks Load -> receives Browser A's bookmark and persists to Browser B localStorage
                [b for b in at_b.sidebar.button if b.label == "Load"][0].click().run()
                self.assertFalse(at_b.exception)
                self.assertIn(q1["question_id"], at_b.session_state.study_state["bookmarks"])
                self.assertIn(q1["question_id"], storage.parse_study_state_json(browser_b_ls["raw"])["bookmarks"])

                # Now that Browser B is armed, mutating a bookmark auto-syncs to users/mishal_sync.json
                [b for b in at_b.button if "Next" in b.label][0].click().run()
                q2 = at_b.session_state.order[at_b.session_state.index]
                [b for b in at_b.button if b.label == "Bookmark"][0].click().run()
                self.assertFalse(at_b.exception)
                cloud_state = at_b.session_state["bg_cloud_sync_state"]
                thread = cloud_state.get("thread")
                if thread is not None:
                    thread.join(timeout=5)
                self.assertIn(q2["question_id"], remote_files["users/mishal_sync.json"]["bookmarks"])
        finally:
            st.cache_resource.clear()


if __name__ == "__main__":
    unittest.main()
