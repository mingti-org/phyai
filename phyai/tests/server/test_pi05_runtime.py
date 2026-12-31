"""Exercise PI0.5 service device routing without accelerator hardware."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import grpc
import pytest
import torch

import phyai.device as devices
from phyai.server.backends import pi05


def _runtime(monkeypatch, kind, *, available=True):
    target = f"{kind}:1"
    device = SimpleNamespace(type=kind, index=1)
    module = Mock()
    module.is_available.return_value = available
    monkeypatch.setitem(devices._backends, kind, SimpleNamespace(module=module))
    original = devices.parse_device

    def parse(value):
        if value is device or value == target:
            return device
        return original(value)

    monkeypatch.setattr(devices, "parse_device", parse)
    config = SimpleNamespace(
        device=SimpleNamespace(target=target, params_dtype=torch.bfloat16)
    )
    monkeypatch.setattr(pi05.EngineConfig, "from_env", lambda base: config)
    plugin = SimpleNamespace(
        checkpoint_dir="unused",
        max_batch_size=1,
        config=SimpleNamespace(
            vision=SimpleNamespace(num_channels=3, image_size=8),
            max_action_dim=32,
            chunk_size=4,
        ),
    )
    monkeypatch.setattr(pi05, "get_tokenizer", Mock())
    processor = Mock()
    processor.postprocess.side_effect = lambda actions: actions[..., :7]
    monkeypatch.setattr(
        pi05.PI05Processor, "from_pretrained", Mock(return_value=processor)
    )
    monkeypatch.setattr(pi05.PI05Runtime, "_make_request", Mock())
    engine = Mock()
    engine.step.return_value = torch.ones(1, 4, 32)
    monkeypatch.setattr(pi05, "Engine", Mock(return_value=engine))
    runtime = pi05.PI05Runtime(
        SimpleNamespace(plugin_args=plugin, config=config),
        None,
        tokenizer_dir="unused",
        image_names=["front"],
        image_shape=(8, 8, 3),
        state_dim=7,
        action_dim=7,
    )
    return runtime, module, device


@pytest.mark.parametrize("kind", ["cuda", "npu"])
def test_service_synchronizes_configured_device(monkeypatch, kind):
    runtime, module, device = _runtime(monkeypatch, kind)
    module.is_available.assert_called_once_with()
    module.synchronize.assert_called_once_with(device)
    actions, _ = runtime.infer([], torch.zeros(1, 7), ["task"], horizon=2)
    assert actions.shape == (1, 2, 7)
    assert module.synchronize.call_args_list == [call(device)] * 3
    with pytest.raises(RuntimeError, match="returned horizon"):
        runtime.infer([], torch.zeros(1, 7), ["task"], horizon=5)


@pytest.mark.parametrize("kind", ["cuda", "npu"])
def test_unavailable_device_fails_before_loading(monkeypatch, kind):
    with pytest.raises(RuntimeError, match=f"{kind.upper()} is required"):
        _runtime(monkeypatch, kind, available=False)
    pi05.get_tokenizer.assert_not_called()


def test_cpu_is_not_a_supported_pi05_target(monkeypatch):
    with pytest.raises(ValueError, match="preprocessing requires"):
        _runtime(monkeypatch, "cpu")


def test_npu_request_adapter(monkeypatch):
    runtime, _, _ = _runtime(monkeypatch, "npu")
    adapter = pi05.PI05RequestAdapter(runtime)
    request = SimpleNamespace(request_id="example", requested_action_horizon=0)
    context = Mock()
    context.abort.side_effect = RuntimeError("aborted")
    monkeypatch.setattr(
        adapter,
        "_validate_and_decode",
        lambda *args: ([], torch.zeros(1, 7), ["task"], False),
    )
    response = adapter.infer(request, context)
    assert response.request_id == request.request_id
    assert list(response.actions.shape) == [4, 7]

    runtime.engine.step.reset_mock()
    context.is_active.return_value = False
    with pytest.raises(RuntimeError, match="aborted"):
        adapter.infer(request, context)
    assert context.abort.call_args.args[0] == grpc.StatusCode.CANCELLED
    runtime.engine.step.assert_not_called()

    context.is_active.return_value = True
    runtime.engine.step.side_effect = torch.OutOfMemoryError()
    with pytest.raises(RuntimeError, match="aborted"):
        adapter.infer(request, context)
    assert context.abort.call_args.args[0] == grpc.StatusCode.RESOURCE_EXHAUSTED
