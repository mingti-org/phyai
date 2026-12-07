"""Deployment request timeouts apply to every role without changing model inputs."""

import os
import unittest
from unittest.mock import patch

from src.vlm.endpoints import client_for


class EndpointTimeoutTest(unittest.TestCase):
    def test_override_for_all_roles_and_replicas(self):
        with patch.dict(os.environ, {"VLM_TIMEOUT_S": "600"}, clear=True):
            for role in ("planner", "executor", "monitor", "memory"):
                self.assertEqual(
                    client_for(role, url="http://localhost/v1").timeout_s, 600
                )
            with patch.dict(
                os.environ, {"QWEN_PLANNER_URL": "http://a/v1,http://b/v1"}
            ):
                self.assertEqual(
                    [c.timeout_s for c in client_for("planner").clients], [600, 600]
                )
            self.assertEqual(
                client_for(
                    "planner", url="http://localhost/v1", timeout_s=12
                ).timeout_s,
                12,
            )

    def test_default_and_invalid_override(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                client_for("planner", url="http://localhost/v1").timeout_s, 60
            )
            for value in ("0", "-1", "nan", "inf", "bad"):
                with patch.dict(os.environ, {"VLM_TIMEOUT_S": value}):
                    with self.assertRaises(ValueError):
                        client_for("planner", url="http://localhost/v1")


if __name__ == "__main__":
    unittest.main()
