"""Unit and Streamlit AppTest coverage for progress persistence, cheat sheets, and practice exam mode."""

import io
import json
import sys
import time
import unittest
from pathlib import Path
from unittest import mock
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
        ):
            at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=20)
            at.run()
            self.assertFalse(at.exception)

            # 1. Answer 1 question on Flashcards and verify persisted in remote_state
            q1 = at.session_state.order[0]
            choice = next(a["text"] for a in q1["answers"] if a["isCorrect"])
            if at.radio:
                at.radio[0].set_value(choice).run()
            else:
                for cb in at.checkbox:
                    if choice in cb.label:
                        cb.set_value(True).run()
                        break
            [b for b in at.button if "Check answer" in b.label][0].click().run()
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


if __name__ == "__main__":
    unittest.main()
