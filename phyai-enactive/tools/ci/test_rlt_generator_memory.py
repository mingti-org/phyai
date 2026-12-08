"""RLT objectives and explicit episode state compose with recurrent action flow."""
from copy import deepcopy
from types import MethodType, SimpleNamespace

import pytest
import torch
from transformers import BatchFeature

from enactive.modeling.components.generator_memory.config import normalize_generator_memory_config
from enactive.modeling.components.generator_memory.ttt_layer import TTTKVBLayer
from enactive.modeling.components.representation_tokens import RLTTokenTransformer
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.layerwise.model import LayerwiseModel
from enactive.training.sft.train_builder import _configure_sequence_collation
from tools.ci.rlt_test_support import tiny_rlt_config
from tools.ci.test_rlt_representation import batch


def _model():
    torch.manual_seed(74)
    config = tiny_rlt_config()
    config.generator_memory = normalize_generator_memory_config({
        "type": "ttt", "fast_hidden_size": 4, "num_register_tokens": 2, "gate_init": 0.1,
    })
    model = LayerwiseModel(config).float()
    model.configure_training(ModelTrainingPolicy(tune_understander=False, tune_generator=True, tune_bridge=False))
    model.configure_representation_training(enabled=True)
    return model


def _tensors(state):
    return tuple(value for layer in state.layers for value in TTTKVBLayer._state_tensors(layer))


@pytest.mark.parametrize("projector,generator", [(False, False), (False, True), (True, False), (True, True)])
def test_generator_freeze_includes_memory_and_preserves_projection_control(projector, generator):
    flow = _model().generator.flow_model
    flow.set_trainable_parameters(tune_projector=projector, tune_diffusion_model=generator)
    assert all(p.requires_grad is generator for p in flow.generator_model.parameters())
    assert all(p.requires_grad is generator for p in flow.generator_memory.parameters())
    assert all(p.requires_grad is projector for p in flow.action_in_proj.parameters())
    assert all(p.requires_grad is projector for p in flow.action_out_proj.parameters())


def test_representation_per_sample_preserves_token_weighted_scalar_and_padding():
    torch.manual_seed(22)
    module = RLTTokenTransformer(input_dim=8, embed_dim=8, prefix_seq_len=4, num_layers=1, num_heads=2)
    hidden = torch.randn(2, 4, 8, requires_grad=True)
    mask = torch.tensor([[True, True, True, False], [True, False, False, False]])
    loss, output = module(hidden, mask)
    separate = torch.stack([module(hidden[index:index + 1], mask[index:index + 1])[0] for index in range(2)])
    torch.testing.assert_close(output["mse_per_sample"], separate)
    torch.testing.assert_close(loss, (separate * mask.sum(1)).sum() / mask.sum())
    output["mse_per_sample"].sum().backward()
    assert hidden.grad is None
    assert module.encoder.rl_token_embed.grad.abs().sum() > 0


def test_joint_single_step_keeps_representation_and_every_memory_layer_live():
    model = _model()
    state = model.initial_fast_state(2)
    before = [value.detach().clone() for value in _tensors(state)]
    output = model(**batch(), memory_state=state, memory_active_mask=torch.tensor([True, False]),
                   memory_temporal_position=torch.zeros(2, dtype=torch.long), memory_create_graph=True,
                   return_loss_per_sample=True)
    torch.testing.assert_close(output["loss"], output["loss_action"] + output["loss_representation"])
    torch.testing.assert_close(output["loss_per_sample"], output["loss_action_per_sample"] + output["loss_representation_per_sample"])
    output["loss"].backward()
    for layer in model.generator_memory_module().layers:
        assert layer.gate.grad is not None and layer.gate.grad.abs().sum() > 0
    for name in ("encoder", "decoder"):
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                   for parameter in getattr(model.rlt_module, name).parameters())
    for old, unchanged, candidate in zip(before, _tensors(state), _tensors(output["memory_state"]), strict=True):
        torch.testing.assert_close(unchanged, old, rtol=0, atol=0)
        torch.testing.assert_close(candidate[1], old[1], rtol=0, atol=0)
    for old, candidate in zip(state.layers, output["memory_state"].layers, strict=True):
        assert any(not torch.equal(a[0], b[0]) for a, b in zip(TTTKVBLayer._state_tensors(old), TTTKVBLayer._state_tensors(candidate), strict=True))


@pytest.mark.parametrize("action_weight,representation_weight", [(0.3, 0.0), (0.3, 2.0), (0.0, 2.0)])
def test_real_sequence_builder_weights_representation_and_excludes_padded_steps(action_weight, representation_weight):
    model = _model()
    if action_weight == 0:
        model.configure_training(ModelTrainingPolicy(tune_understander=False, tune_generator=False, tune_bridge=False))
        model.configure_representation_training(enabled=True)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.validate_sequence_training(
        {"sequence": {"mode": "full_episode"}}, SimpleNamespace(), SimpleNamespace(),
        action_weight=action_weight, language_weight=0.0, representation_weight=representation_weight,
    )
    _, adapter = _configure_sequence_collation(
        model, lambda value: value, collation_contract="trajectory_sequence",
        runtime_args=SimpleNamespace(sequence_tbptt_segment_length=2, policy_distillation_weight=0.0),
        action_loss_weight=action_weight, representation_loss_weight=representation_weight, prompt_path=None,
    )
    steps = [batch() for _ in range(3)]
    for timestep, step in enumerate(steps):
        step["input_ids"] = step["input_ids"] + timestep
        step.pop("noise")
        step.pop("time")
    active = torch.tensor([[True, True, True], [True, False, False]])
    inputs = dict(sequence_steps=steps, step_mask=active, action_loss_mask=active.clone(),
                  sequence_tbptt_segment_length=2, sequence_noise=torch.ones(2, 3, 3, 2),
                  sequence_time=torch.full((2, 3), 0.5), compute_lm_loss=False)
    objectives, states, positions = [], [], []
    def forward(payload):
        output = model(**payload)
        positions.append(payload["memory_temporal_position"].clone())
        states.append(output["memory_state"].detached())
        objectives.append((action_weight * output["loss_action_per_sample"]
                           + representation_weight * output["loss_representation_per_sample"]).detach())
        return output["loss"], output
    result = adapter(model=model, inputs=inputs, forward_step=forward,
                     backward_fragment=lambda loss, **_: loss.backward())
    expected = (torch.stack(objectives, dim=1) * active).sum() / active.sum()
    torch.testing.assert_close(result["loss"], expected)
    assert [position.tolist() for position in positions] == [[0, 0], [1, 1], [2, 1]]
    for first, final in zip(_tensors(states[0]), _tensors(states[-1]), strict=True):
        torch.testing.assert_close(first[1], final[1], rtol=0, atol=0)
    gradients = [parameter.grad for parameter in model.rlt_module.parameters()]
    if representation_weight:
        assert any(gradient is not None and gradient.abs().sum() > 0 for gradient in gradients)
    else:
        assert all(gradient is None or torch.count_nonzero(gradient) == 0 for gradient in gradients)
    if action_weight:
        assert all(layer.gate.grad is not None and layer.gate.grad.abs().sum() > 0 for layer in model.generator_memory_module().layers)
    else:
        assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith("rlt_module."))
        torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001, weight_decay=0.1).step()
        changed = {name for name, value in model.state_dict().items() if not torch.equal(value, before[name])}
        assert any(name.startswith("rlt_module.encoder.") for name in changed)
        assert any(name.startswith("rlt_module.decoder.") for name in changed)
        assert all(name.startswith("rlt_module.") for name in changed)
    assert all(not value.requires_grad for value in _tensors(result["memory_state"]))


def _inference_inputs():
    payload = batch()
    return dict(input_ids=payload["input_ids"][:1], attention_mask=payload["attention_mask"][:1],
                action_input=BatchFeature({"state": payload["action_input"]["state"][:1]}),
                initial_noise=torch.ones(1, 3, 2), num_inference_steps=2, action_dim=2)


def test_recurrent_representation_inference_and_checkpoint_are_reproducible(tmp_path):
    model = _model().eval()
    model.save_pretrained(tmp_path)
    restored = LayerwiseModel.from_pretrained(tmp_path, torch_dtype="auto").eval()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    # Exact persisted tensors; bound independently allocated CPU execution to
    # two FP32 epsilons, while same-instance reset/replay stays bit-exact below.
    checkpoint_rtol = 2 * torch.finfo(torch.float32).eps
    original_state, restored_state = model.initial_policy_state(1), restored.initial_policy_state(1)
    outputs = []
    for step in range(2):
        one = model.get_action(**_inference_inputs(), policy_state=original_state)
        two = restored.get_action(**_inference_inputs(), policy_state=restored_state)
        for key in ("action_pred_full", "z_rl"):
            torch.testing.assert_close(one[key], two[key], rtol=checkpoint_rtol, atol=0)
        original_state, restored_state = one["policy_state"], two["policy_state"]
        assert original_state.observation_sequence == step + 1
        for left, right in zip(_tensors(original_state.memory_state), _tensors(restored_state.memory_state), strict=True):
            # Derived recurrence uses a max-norm bound so near-zero entries
            # do not demand sub-roundoff accuracy; a zero tensor stays exact.
            torch.testing.assert_close(left, right, rtol=0, atol=checkpoint_rtol * right.detach().abs().amax().item())
        outputs.append(one)
    assert not torch.equal(outputs[0]["action_pred_full"], outputs[1]["action_pred_full"])
    replay = model.get_action(**_inference_inputs(), policy_state=model.initial_policy_state(1))
    torch.testing.assert_close(replay["action_pred_full"], outputs[0]["action_pred_full"], rtol=0, atol=0)
    for left, right in zip(_tensors(replay["policy_state"].memory_state),
                           _tensors(outputs[0]["policy_state"].memory_state), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_rl_worker_commits_once_per_observation_and_resets_between_episodes(monkeypatch):
    import asyncio
    pytest.importorskip("rlinf")
    from enactive.modeling.models.common.rlt_actor import RLTActor
    from enactive.runtime.inference.common.precision import InferencePrecision
    from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTRolloutWorker
    from tools.ci.test_rlt_native import encoding

    model = _model().eval()
    versions = {name: value._version for name, value in model.named_parameters()}
    model._pi05_policy_num_inference_steps = 2
    model._pi05_policy_action_dim = 2
    inputs = _inference_inputs()
    inputs.pop("num_inference_steps")
    inputs.pop("action_dim")
    # Supply already-preprocessed tiny inputs; feature extraction, native policy
    # inference, RLT encoding and memory transitions remain the real methods.
    monkeypatch.setattr(model, "build_policy_inputs", lambda **_: deepcopy(inputs))
    monkeypatch.setattr(model, "decode_policy_actions", lambda output, **_: output["action_pred_full"][0].numpy())
    worker = SimpleNamespace(features=model, feature_precision=InferencePrecision("fp32"),
                             device=torch.device("cpu"), version=3,
                             cfg=SimpleNamespace(runner=SimpleNamespace(only_eval=True)),
                             actor=RLTActor(z_dim=8, proprio_dim=2, action_dim=2, chunk_size=3,
                                            hidden_dim=8, action_encoding=encoding()))
    states = []
    original = EnactiveRLTRolloutWorker.features_for
    def features_for(self, raw, *, policy_state=None):
        states.append(policy_state.observation_sequence)
        return original(self, raw, policy_state=policy_state)
    worker.features_for = MethodType(features_for, worker)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 0)

    class Awaitable:
        def __init__(self, value):
            self.value = value
        async def async_wait(self):
            return self.value
    class Channel:
        def __init__(self, values=()):
            self.values, self.output = iter(values), []
        def get(self, **_):
            return Awaitable(next(self.values))
        def put(self, value, **_):
            self.output.append(value)
    raw = {"instruction": "move", "rgb_views": {}, "proprio_state": [0.1, 0.1]}
    requests = [dict(kind=kind, source="vla", reuse_features=cached, raw=raw)
                for kind, cached in (("act", False), ("act_cached", True), ("features", False), ("act_cached", True))]
    requests.append({"kind": "end"})
    observations = []
    for _ in range(2):
        sink = Channel()
        asyncio.run(EnactiveRLTRolloutWorker.generate(worker, Channel(requests), sink))
        observations.append(sink.output)
    assert states == [0, 1, 0, 1]
    for episode in observations:
        for item in episode:
            assert "policy_state" not in item["obs"]
        for first, cached in ((episode[0], episode[1]), (episode[2], episode[3])):
            for key in ("z_rl", "proprio", "ref_chunk"):
                torch.testing.assert_close(first["obs"][key], cached["obs"][key], rtol=0, atol=0)
    for first, reset in zip(observations[0], observations[1], strict=True):
        torch.testing.assert_close(first["obs"]["ref_chunk"], reset["obs"]["ref_chunk"], rtol=0, atol=0)
    assert {name: value._version for name, value in model.named_parameters()} == versions
