"""Unit tests for L3 QwenClient (no global RECORDER), DaggerClient, and PromptComposer."""

from __future__ import annotations

import unittest

import src.vlm.client as vlm_client
from src.contracts.profiles import load_env_profile
from src.contracts.robot import Capabilities
from src.prompts.composer import PromptComposer
from src.skills.registry import build_skill_registry
from src.vlm.client import QwenClient, VlmReply, parse_json_reply
from src.vlm.router import DaggerClient, InterventionPolicy


class _FakeReply:
    def __init__(self, payload: str, status: int = 200) -> None:
        self.status_code = status
        self.text = payload
        self._payload = payload

    def json(self):
        return {
            "choices": [
                {"message": {"content": self._payload}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    def close(self) -> None:
        return


class TestVlmAndPromptComposer(unittest.TestCase):
    def test_no_global_recorder_and_explicit_instance_recorder_works(self) -> None:
        self.assertFalse(hasattr(vlm_client, "RECORDER"))
        recorded = []
        client = QwenClient(
            url="http://127.0.0.1:8081/v1",
            post=lambda url, **kw: _FakeReply('{"ok": true}'),
            recorder=lambda *args, **kw: (recorded.append(args[0]) or 1),
        )
        client.role = "executor"
        reply = client.ask_json("hello")
        self.assertTrue(reply.ok)
        self.assertEqual(reply.data, {"ok": True})
        self.assertEqual(recorded, ["executor"])
        self.assertEqual(reply.recording_call_id, 1)

    def test_parse_json_reply_handles_think_and_fences(self) -> None:
        data, how = parse_json_reply(
            '<think>reasoning</think>\n```json\n{"done": true}\n```'
        )
        self.assertEqual(data, {"done": True})
        self.assertEqual(how, "fenced")

    def test_dagger_intervenes_on_invalid_student_json(self) -> None:
        class _Stub:
            def __init__(self, reply: VlmReply) -> None:
                self._r = reply

            def ask_json(self, *a, **kw) -> VlmReply:
                return self._r

        dagger = DaggerClient(
            role="executor",
            student=_Stub(VlmReply(data=None, error="bad json")),
            teacher=_Stub(VlmReply(data={"done": True})),
            policy=InterventionPolicy(mode="dagger_on_failure", on_invalid_json=True),
        )
        out = dagger.ask_json("prompt")
        self.assertTrue(out.ok)
        self.assertEqual(out.routing["actor"], "teacher")
        self.assertTrue(out.routing["intervened"])

    def test_capture_service_prompt_extends_workbench(self) -> None:
        profile = load_env_profile("spacesim_capture_service")
        reg = build_skill_registry(profile.skills)
        composed = PromptComposer().compose(
            profile, Capabilities(backend_name="spacesim_capture_service"), reg.specs()
        )
        self.assertIn("envs/spacesim_workbench.yaml", composed.loaded_layers)
        self.assertIn("envs/spacesim_capture_service.yaml", composed.loaded_layers)
        self.assertIn("skills/capture_handoff.yaml", composed.loaded_layers)


if __name__ == "__main__":
    unittest.main()
