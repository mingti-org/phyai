"""Failure evidence and real session ACK shapes; no model/native assets needed."""

import errno
import json
import json_numpy
import numpy as np
from enactive.core.common.wire_io import policy_payload_digest
from types import SimpleNamespace

import requests

import pytest

from enactive.core.common.policy_protocol import resource_error_kind, validate_episode_end


@pytest.mark.parametrize("error,kind", [
    (MemoryError(), "cpu_oom"),
    (OSError(errno.ENOMEM, "allocation failed"), "cpu_oom"),
    (RuntimeError("native traceback:\nMemoryError: unable to allocate"), "cpu_oom"),
    (RuntimeError("DefaultCPUAllocator: can't allocate memory"), "cpu_oom"),
    (RuntimeError("CUDA out of memory"), "cuda_oom"),
    (RuntimeError("EVTBench worker protocol closed (terminated_by=SIGKILL)"), "unknown_termination"),
    (RuntimeError("disconnected"), "execution_error"),
])
def test_resource_failure_classification(error, kind):
    assert resource_error_kind(error) == kind


@pytest.mark.parametrize("message,kind", [
    ("torch.OutOfMemoryError: CUDA out of memory\nMemoryError: host allocation failed", "cpu_oom"),
    ("numpy._core._exceptions._ArrayMemoryError: Unable to allocate 8.00 GiB for an array", "cpu_oom"),
    ("CUDA out of memory\nworker terminated_by=SIGKILL", "unknown_termination"),
    ("torch.OutOfMemoryError: CUDA out of memory", "cuda_oom"),
])
def test_resource_failure_log_evidence_priority(message, kind):
    assert resource_error_kind(message) == kind


@pytest.mark.parametrize("link,message,inner,kind", [
    ("__cause__", "CUDA out of memory", MemoryError(), "cpu_oom"),
    ("__context__", "worker terminated_by=SIGKILL", OSError(errno.ENOMEM, "allocation failed"), "cpu_oom"),
    ("__cause__", "CUDA out of memory", RuntimeError("worker terminated_by=SIGKILL"), "unknown_termination"),
])
def test_resource_failure_chain_evidence_priority(link, message, inner, kind):
    error = RuntimeError(message)
    setattr(error, link, inner)
    assert resource_error_kind(error) == kind


@pytest.mark.parametrize("message", ["CUDA out of memory", "worker terminated_by=SIGKILL"])
def test_resource_failure_http_cpu_evidence_overrides_outer_error(message):
    error = requests.HTTPError(
        message, response=SimpleNamespace(json=lambda: {"error_kind": "cpu_oom"}),
    )
    assert resource_error_kind(error) == "cpu_oom"


@pytest.mark.parametrize("result", [
    {"status": "success", "event_id": "end"},
    {"ok": True, "event_id": "end"},
])
def test_real_positive_ack_shapes(result):
    assert validate_episode_end(result, "end") is result


@pytest.mark.parametrize("result", [
    {"status": "success"}, {"ok": True, "event_id": "foreign"},
    {"ok": False, "status": "success", "event_id": "end"},
    {"ok": True, "status": "ignored", "event_id": "end"}, [], None,
])
def test_invalid_ack_never_confirms_release(result):
    with pytest.raises(ValueError, match="not acknowledged"):
        validate_episode_end(result, "end")


def test_policy_http_reports_host_allocation_failure():
    from fastapi.testclient import TestClient
    from enactive.runtime.inference.service import create_policy_app
    def act(_request):
        raise MemoryError()
    with TestClient(create_policy_app(status=lambda: {}, reset=lambda: {}, act=act)) as client:
        response = client.post("/act", json={})
    assert response.status_code == 500
    assert response.json()["error_kind"] == "cpu_oom"
    assert resource_error_kind(requests.HTTPError(response=SimpleNamespace(json=response.json))) == "cpu_oom"


def test_policy_digest_matches_raw_wire_and_decoded_numpy_payloads():
    payload = {"observation": {"proprio": np.arange(4, dtype=np.float32).reshape(2, 2), "step_id": 0}}
    wire = json.loads(json_numpy.dumps(payload))
    wire["observation"] = dict(reversed(list(wire["observation"].items())))
    assert policy_payload_digest(payload) == policy_payload_digest(wire)
    for changed in (
        np.arange(4, dtype=np.float64).reshape(2, 2),
        np.arange(4, dtype=np.float32),
        np.zeros((2, 2), dtype=np.float32),
    ):
        assert policy_payload_digest(payload) != policy_payload_digest({"observation": {"proprio": changed, "step_id": 0}})


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf"), object()])
def test_policy_digest_rejects_invalid_json_values(invalid):
    with pytest.raises((TypeError, ValueError)):
        policy_payload_digest({"observation": {"timestamp_s": invalid}})
