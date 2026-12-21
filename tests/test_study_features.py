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
    def test_record_reset_and_cheat_sheet_roundtrip_with_remote_storage(self):
        remote_raw = {}

        def fake_urlopen(req, timeout=20):
            if req.get_method() == "GET":
                if not remote_raw:
                    raise urllib.error.HTTPError(
                        url="https://example.supabase.co/storage/v1/object/default/s",
                        code=404,
                        msg="Not Found",
                        hdrs=None,
                        fp=io.BytesIO(b'{"error":"not_found"}'),
                    )
                return FakeResponse(json.dumps(remote_raw).encode("utf-8"))
            if req.get_method() == "POST":
                remote_raw.clear()
                remote_raw.update(json.loads(req.data.decode("utf-8")))
                return FakeResponse(b'{"Key":"ok"}')
            raise AssertionError(f"Unexpected method {req.get_method()}")

        q1 = SAMPLE_PMLE[0]
        q2 = {**SAMPLE_PMLE[1], "question_id": "gcp-ace-t01", "section_name": "Google Cloud Associate Cloud Engineer"}

        with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
            storage, "_object_url", return_value=("https://example.supabase.co/storage/v1/object/default/s", "key")
        ), mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            s = storage.record_attempt(q1, ["Wrong"], False)
            s = storage.record_attempt(q2, ["Right"], True)
            self.assertEqual(len(s["attempts"]), 2)
            self.assertEqual(len(s["attempt_log"]), 2)

            # Reset only PMLE to 0, keep ACE
            s = storage.reset_progress(["Google Cloud Professional ML Engineer"])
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
            s = storage.add_cheat_sheet_cards(cards)
            self.assertEqual(len(s["cheat_sheets"]), 1)
            s = storage.toggle_cheat_card_mastered("cs-1")
            self.assertTrue(s["cheat_sheets"][0]["mastered"])
            s = storage.delete_cheat_card("cs-1")
            self.assertEqual(s["cheat_sheets"], [])

            # Reset all progress to 0
            s = storage.reset_progress(None)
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
        remote_state = storage.default_study_state()

        def fake_load_state():
            return storage.normalize_study_state(json.loads(json.dumps(remote_state)))

        def fake_write_obj(filename, data):
            if filename == storage.STUDY_STATE_FILENAME:
                remote_state.clear()
                remote_state.update(json.loads(json.dumps(data)))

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
                if name == "flashcard_question_bridge":
                    return SimpleNamespace(prefetch=None, action=queued_fc_action.pop("action", None))
                return SimpleNamespace(prefs=None)

            return mount

        st.cache_resource.clear()
        try:
            with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
                storage, "load_explanations", return_value={}
            ), mock.patch.object(
                storage, "load_study_state", side_effect=fake_load_state
            ), mock.patch.object(
                storage, "_write_json_object", side_effect=fake_write_obj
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

                # 1. Answer 1 question on Flashcards and verify persisted in background to remote_state
                q1 = at.session_state.order[0]
                choices = [a["text"] for a in q1["answers"] if a["isCorrect"]]
                queued_fc_action["action"] = {
                    "id": "study-act-1",
                    "type": "check",
                    "qid": q1["question_id"],
                    "selected": choices,
                }
                at.run()
                if "bg_attempt_jobs" in at.session_state:
                    for aj in list(at.session_state["bg_attempt_jobs"].values()):
                        if aj.get("thread") is not None:
                            aj["thread"].join(timeout=5)
                self.assertIn(q1["question_id"], remote_state["attempts"])

                # 2. Switch to Cheat Sheets -> Generate card -> Flip -> Mark mastered
                at.segmented_control[0].set_value("Cheat Sheets").run()
                self.assertFalse(at.exception)
                [b for b in at.button if "Generate Cheat Sheet Cards" in b.label][0].click().run()
                self.assertFalse(at.exception)
                self.assertEqual(len(remote_state["cheat_sheets"]), 1)
                [b for b in at.button if "Flip Card" in b.label][0].click().run()
                self.assertTrue(any("Mock Rule Back" in m.value for m in at.markdown))
                [b for b in at.button if "Mark mastered" in b.label][0].click().run()
                self.assertTrue(remote_state["cheat_sheets"][0]["mastered"])

                # 3. Switch to Practice Exam -> Start Quick Sprint -> Submit -> Confirm
                at.segmented_control[0].set_value("Practice Exam").run()
                self.assertFalse(at.exception)
                [r for r in at.radio if r.label == "Length"][0].set_value("Quick Sprint (10 questions · 25 min)").run()
                [b for b in at.button if "Start Practice Exam" in b.label][0].click().run()
                self.assertFalse(at.exception)
                self.assertIsNotNone(remote_state["exam_session"])
                self.assertEqual(len(remote_state["exam_session"]["question_ids"]), 10)
                [b for b in at.button if "Submit exam" in b.label][0].click().run()
                [b for b in at.button if b.label == "Confirm"][0].click().run()
                self.assertFalse(at.exception)
                self.assertEqual(len(remote_state["exam_history"]), 1)

                # 4. Back to Flashcards -> Restart progress to 0
                at.segmented_control[0].set_value("Flashcards").run()
                self.assertFalse(at.exception)
                [b for b in at.sidebar.button if "Restart progress to 0" in b.label][0].click().run()
                [b for b in at.sidebar.button if "All exams" in b.label][0].click().run()
                self.assertFalse(at.exception)
                self.assertEqual(remote_state["attempts"], {})
                self.assertEqual(remote_state["attempt_log"], [])
        finally:
            st.cache_resource.clear()

    def test_answer_correction_from_explanation_updates_permanently_and_regrades(self):
        remote_state = storage.default_study_state()
        remote_expl = {}

        def fake_load_state():
            return storage.normalize_study_state(json.loads(json.dumps(remote_state)))

        def fake_write_obj(filename, data):
            if filename == storage.STUDY_STATE_FILENAME:
                remote_state.clear()
                remote_state.update(json.loads(json.dumps(data)))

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
                if name == "flashcard_question_bridge":
                    return SimpleNamespace(prefetch=None, action=queued_fc_action.pop("action", None))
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
                storage, "load_study_state", side_effect=fake_load_state
            ), mock.patch.object(
                storage, "_write_json_object", side_effect=fake_write_obj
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
                if "bg_attempt_jobs" in at.session_state:
                    for aj in list(at.session_state["bg_attempt_jobs"].values()):
                        if aj.get("thread") is not None:
                            aj["thread"].join(timeout=5)
                jobs = at.session_state["bg_explanation_jobs"] if "bg_explanation_jobs" in at.session_state else {}
                if qid in jobs:
                    jobs[qid]["thread"].join(timeout=5)
                    at.run()

                self.assertFalse(at.exception)
                self.assertIn(qid, remote_state["answer_overrides"])
                self.assertEqual(remote_state["answer_overrides"][qid]["correct_texts"], [wrong_choice])
                self.assertTrue(remote_state["attempts"][qid]["correct"])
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
        remote_state = storage.default_study_state()
        with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
            storage, "load_explanations", return_value={}
        ), mock.patch.object(
            storage, "load_study_state", side_effect=lambda: storage.normalize_study_state(remote_state)
        ), mock.patch.object(
            storage, "_write_json_object", side_effect=lambda f, d: remote_state.update(d)
        ):
            at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=20)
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
        self.assertGreaterEqual(len(aws_qs), 1900)
        plan = practice_exam.build_exam_plan(aws_qs, ["AWS Certified Cloud Practitioner (CLF-C02)"], 65)
        self.assertEqual(sum(r["target"] for r in plan), 65)
        self.assertGreaterEqual(len([r for r in plan if r["weight"] > 0]), 4)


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
    def test_bookmark_and_filter_flow_in_apptest(self):
        remote_state = storage.default_study_state()

        def fake_load_state():
            return storage.normalize_study_state(json.loads(json.dumps(remote_state)))

        def fake_write_obj(filename, data):
            if filename == storage.STUDY_STATE_FILENAME:
                remote_state.clear()
                remote_state.update(json.loads(json.dumps(data)))

        import streamlit as st
        from types import SimpleNamespace

        def comp_factory(name, **comp_kwargs):
            def mount(**call_kwargs):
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
                storage, "load_study_state", side_effect=fake_load_state
            ), mock.patch.object(
                storage, "_write_json_object", side_effect=fake_write_obj
            ), mock.patch("streamlit.components.v2.component", side_effect=comp_factory):
                at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=20)
                at.run()
                self.assertFalse(at.exception)

                q = at.session_state.order[at.session_state.index]
                qid = q["question_id"]
                [b for b in at.button if b.label == "Bookmark"][0].click().run()
                self.assertFalse(at.exception)
                self.assertIn(qid, remote_state["bookmarks"])

                at.sidebar.selectbox[0].set_value("Bookmarked").run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.session_state.order), 1)
                self.assertEqual(at.session_state.order[0]["question_id"], qid)
        finally:
            st.cache_resource.clear()


if __name__ == "__main__":
    unittest.main()
