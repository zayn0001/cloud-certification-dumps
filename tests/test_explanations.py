"""Unit tests for config, storage, and Gemini explainer helpers."""

import io
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
import explainer
import storage


SAMPLE_QUESTION = {
    "question_id": "gcp-ace-0001",
    "prompt": "Which storage class is best for data accessed less than once a year?",
    "answers": [
        {"text": "Standard", "isCorrect": False, "explanation": ""},
        {"text": "Archive", "isCorrect": True, "explanation": ""},
    ],
    "tags": [],
    "question_choice_type": "multiple_choice",
    "section_name": "Google Cloud Associate Cloud Engineer",
    "bloom_level": "",
    "idea_text": "",
}


class FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestConfig(unittest.TestCase):
    def test_reads_env_before_dotenv_and_defaults(self):
        with mock.patch.dict("os.environ", {"GEMINI_MODEL": "custom-model"}, clear=False):
            self.assertEqual(config.get_setting("GEMINI_MODEL", "fallback"), "custom-model")
        self.assertEqual(config.get_setting("NONEXISTENT_SETTING_XYZ", "fallback"), "fallback")


class TestStorage(unittest.TestCase):
    def test_load_explanations_returns_empty_on_supabase_400_not_found(self):
        err = urllib.error.HTTPError(
            url="https://example.supabase.co/storage/v1/object/default/x",
            code=400,
            msg="Bad Request",
            hdrs=None,
            fp=io.BytesIO(b'{"statusCode":"404","error":"not_found","message":"Object not found","code":"NoSuchKey"}'),
        )
        with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
            storage, "_object_url", return_value=("https://example.supabase.co/storage/v1/object/default/x", "key")
        ), mock.patch("urllib.request.urlopen", side_effect=err):
            self.assertEqual(storage.load_explanations(), {})

    def test_save_and_delete_merge_with_remote(self):
        remote_state = {
            "other-1": {"question_id": "other-1", "explanation": "existing"}
        }
        uploaded = {}

        def fake_urlopen(req, timeout=20):
            if req.get_method() == "GET":
                return FakeResponse(json.dumps(remote_state).encode("utf-8"))
            if req.get_method() == "POST":
                uploaded["data"] = json.loads(req.data.decode("utf-8"))
                return FakeResponse(b'{"Key":"ok"}')
            raise AssertionError(f"Unexpected method {req.get_method()}")

        with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
            storage, "_object_url", return_value=("https://example.supabase.co/storage/v1/object/default/x", "key")
        ), mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            updated = storage.save_explanation(SAMPLE_QUESTION, "Archive is cheapest.", "gemini-3.5-flash-lite", "wrong_answer")
            self.assertIn("other-1", updated)
            self.assertIn("gcp-ace-0001", updated)
            self.assertEqual(updated["gcp-ace-0001"]["trigger"], "wrong_answer")
            self.assertEqual(uploaded["data"]["gcp-ace-0001"]["correct_answers"], ["Archive"])

            remote_state = updated
            after_delete = storage.delete_explanation("gcp-ace-0001")
            self.assertNotIn("gcp-ace-0001", after_delete)
            self.assertIn("other-1", after_delete)


class TestExplainer(unittest.TestCase):
    def test_build_prompt_marks_correct_and_incorrect(self):
        prompt = explainer.build_prompt(SAMPLE_QUESTION)
        self.assertIn("[CORRECT] Archive", prompt)
        self.assertIn("[INCORRECT] Standard", prompt)
        self.assertIn("Google Cloud Associate Cloud Engineer", prompt)

    def test_generate_explanation_parses_gemini_response(self):
        fake_payload = {
            "candidates": [
                {"content": {"parts": [{"text": "## Explanation\nArchive is for cold backups."}]}}
            ]
        }
        with mock.patch.object(explainer, "get_setting", side_effect=lambda k, d="": "fake-key" if k == "GEMINI_API_KEY" else "gemini-3.5-flash-lite"), mock.patch(
            "urllib.request.urlopen", return_value=FakeResponse(json.dumps(fake_payload).encode("utf-8"))
        ):
            text, model_used = explainer.generate_explanation(SAMPLE_QUESTION)
            self.assertEqual(model_used, "gemini-3.5-flash-lite")
            self.assertIn("Archive is for cold backups.", text)


try:
    from streamlit.testing.v1 import AppTest

    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False


@unittest.skipUnless(HAS_STREAMLIT, "streamlit not installed in this Python environment")
class TestStreamlitAppFlow(unittest.TestCase):
    def test_wrong_answer_caches_and_correct_answer_allows_manual_explanation(self):
        stored = {}

        def fake_load():
            return dict(stored)

        def fake_save(q, text, model, trigger):
            stored[q["question_id"]] = storage.build_record(
                q, text, model, trigger, existing=stored.get(q["question_id"])
            )
            return dict(stored)

        def fake_del(qid):
            stored.pop(qid, None)
            return dict(stored)

        study_state = storage.default_study_state()

        def fake_load_state():
            return storage.normalize_study_state(json.loads(json.dumps(study_state)))

        def fake_write_obj(filename, data):
            if filename == storage.STUDY_STATE_FILENAME:
                study_state.clear()
                study_state.update(json.loads(json.dumps(data)))

        gate = threading.Event()
        import streamlit as st
        from types import SimpleNamespace

        def gated_generate(question):
            gate.wait(timeout=5)
            return ("### Why\nDetailed mock explanation.", "gemini-3.5-flash-lite")

        last_fc_data = {}
        queued_fc_events = {}
        action_seq = [0]

        def component_factory(name, **comp_kwargs):
            def mount(**call_kwargs):
                data = call_kwargs.get("data") or {}
                if name == "flashcard_question_bridge":
                    last_fc_data.clear()
                    last_fc_data.update(data)
                    return SimpleNamespace(
                        prefetch=queued_fc_events.pop("prefetch", None),
                        action=queued_fc_events.pop("action", None),
                    )
                return SimpleNamespace(prefs=None)

            return mount

        def submit_fc_check(at_obj, q_obj, selected_list):
            action_seq[0] += 1
            queued_fc_events["action"] = {
                "id": f"test-act-{action_seq[0]}",
                "type": "check",
                "qid": q_obj["question_id"],
                "selected": list(selected_list),
            }
            at_obj.run()
            if "bg_attempt_jobs" in at_obj.session_state:
                for aj in list(at_obj.session_state["bg_attempt_jobs"].values()):
                    if aj.get("thread") is not None:
                        aj["thread"].join(timeout=5)

        st.cache_resource.clear()
        try:
            with mock.patch.object(storage, "is_configured", return_value=True), mock.patch.object(
                storage, "load_explanations", side_effect=fake_load
            ), mock.patch.object(storage, "save_explanation", side_effect=fake_save), mock.patch.object(
                storage, "delete_explanation", side_effect=fake_del
            ), mock.patch.object(
                storage, "load_study_state", side_effect=fake_load_state
            ), mock.patch.object(
                storage, "_write_json_object", side_effect=fake_write_obj
            ), mock.patch.object(
                explainer,
                "generate_explanation",
                side_effect=gated_generate,
            ) as gen_mock, mock.patch(
                "streamlit.components.v2.component", side_effect=component_factory
            ):
                at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "main.py"), default_timeout=15)
                at.run()
                self.assertFalse(at.exception)

                at.sidebar.text_input[0].set_value("42").run()
                self.assertFalse(at.exception)

                # 0. Answer is NOT sent to browser before 5-second dwell; prefetch delivers it after 5s
                q1 = at.session_state.order[at.session_state.index]
                self.assertEqual(last_fc_data.get("dwell_ms"), 5000)
                self.assertIsNone(last_fc_data.get("answer_payload"))
                queued_fc_events["prefetch"] = {"qid": q1["question_id"], "ts": 5001}
                at.run()
                self.assertFalse(at.exception)
                self.assertIsNotNone(last_fc_data.get("answer_payload"))
                self.assertEqual(last_fc_data["answer_payload"]["qid"], q1["question_id"])

                # 1. Answer first question wrong -> shows correct answer immediately & runs attempt+explanation in background
                wrong_choice = next(a["text"] for a in q1["answers"] if not a["isCorrect"])
                correct_choice_q1 = next(a["text"] for a in q1["answers"] if a["isCorrect"])
                submit_fc_check(at, q1, [wrong_choice])
                self.assertFalse(at.exception)
                self.assertTrue(any("Not quite." in e.value for e in at.error))
                self.assertTrue(any(correct_choice_q1 in m.value for m in at.markdown))
                self.assertTrue(any("Generating detailed explanation in the background" in i.value for i in at.info))
                self.assertIn(q1["question_id"], study_state["attempts"])
                self.assertNotIn(q1["question_id"], stored)

                # Release background Gemini call, wait for completion, then verify card updates cleanly
                gate.set()
                job = at.session_state.bg_explanation_jobs[q1["question_id"]]
                job["thread"].join(timeout=5)
                at.run()
                self.assertFalse(at.exception)
                self.assertIn(q1["question_id"], stored)
                self.assertEqual(gen_mock.call_count, 1)
                self.assertTrue(any("Detailed mock explanation." in m.value for m in at.markdown))

                # 2. Answer second question right -> no auto call, manual button creates and stores
                [b for b in at.button if "Next" in b.label][0].click().run()
                q2 = at.session_state.order[at.session_state.index]
                self.assertIsNone(last_fc_data.get("answer_payload"))
                correct_choices = [a["text"] for a in q2["answers"] if a["isCorrect"]]
                submit_fc_check(at, q2, correct_choices)
                self.assertFalse(at.exception)
                self.assertNotIn(q2["question_id"], stored)
                self.assertEqual(gen_mock.call_count, 1)

                [b for b in at.button if "Create detailed explanation" in b.label][0].click().run()
                self.assertFalse(at.exception)
                self.assertIn(q2["question_id"], stored)
                self.assertEqual(gen_mock.call_count, 2)

                # 3. Persisted progress survives seed change; after resetting to 0, missing q1 reuses cached explanation
                at.sidebar.text_input[0].set_value("42").run()
                at.sidebar.text_input[0].set_value("99").run()
                idx_q1 = next(i for i, item in enumerate(at.session_state.order) if item["question_id"] == q1["question_id"])
                at.sidebar.number_input[0].set_value(idx_q1 + 1).run()
                at.sidebar.button[0].click().run()
                self.assertIn(q1["question_id"], at.session_state.study_state["attempts"])
                [b for b in at.button if "Try again" in b.label][0].click().run()
                submit_fc_check(at, q1, [wrong_choice])
                self.assertFalse(at.exception)
                self.assertEqual(gen_mock.call_count, 2)  # Reused cached explanation!

                # 4. Switch to Explanations navbar view
                at.segmented_control[0].set_value("Explanations").run()
                self.assertFalse(at.exception)
                self.assertTrue(any("Saved Explanations" in s.value for s in at.subheader))
                self.assertTrue(any(q1["question_id"] in c.value for c in at.caption))
                self.assertTrue(any(q2["question_id"] in c.value for c in at.caption))
        finally:
            st.cache_resource.clear()


if __name__ == "__main__":
    unittest.main()
