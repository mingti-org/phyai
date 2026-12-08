"""CPU contracts for opt-in sequence losses and the non-ICL TTT model API."""
from types import SimpleNamespace

import pytest
import torch
from transformers import BatchFeature

from enactive.modeling.models.common.flow_matching_loss import compute_flow_matching_action_losses
from enactive.modeling.models.layerwise.action_flow.generator import ActionFlowGenerator
from enactive.modeling.models.layerwise.action_flow.model import ActionFlowCore
from tools.ci.test_generator_memory_integration import (
    _context_inputs,
    _fast_state_tensors,
    _flow,
    _install_toy_flow_paths,
)


def _loss_args(pred, *, auxiliary=False):
    return dict(
        pred_velocity=pred,
        target_velocity=torch.zeros_like(pred),
        action_mask=torch.tensor([
            [[True, False, False, False]] * 3,
            [[True, True, True, True]] * 3,
        ]),
        config=SimpleNamespace(
            velocity_smooth_weight=0.2 if auxiliary else 0.0,
            relative_aux_endpoint_loss_weight=0.3,
            relative_aux_heading_loss_weight=0.4,
            relative_aux_yaw_range_loss_weight=0.5,
            abs_loss_update_interval=1,
            abs_loss_scale_warmup_steps=4,
        ),
        trajectory_mode="relative",
        use_aux_abs_loss=auxiliary,
        noisy_trajectory=torch.zeros_like(pred),
        clean_actions=torch.zeros_like(pred),
        t=torch.full((2, 1, 1), 0.5),
        action_min=-torch.ones(4),
        action_max=torch.ones(4),
        traj_min=-torch.ones(3, 4),
        traj_max=torch.ones(3, 4),
        training=True,
    )


@pytest.mark.parametrize("auxiliary", [False, True])
def test_optin_preserves_default_scalar_gradient_and_scale(auxiliary):
    pred = torch.linspace(-0.8, 0.8, 24).reshape(2, 3, 4).requires_grad_()
    args = _loss_args(pred, auxiliary=auxiliary)
    default, scale, step = compute_flow_matching_action_losses(**args)
    optin, opt_scale, opt_step = compute_flow_matching_action_losses(
        **args, return_loss_per_sample=True,
    )
    assert "loss_action_per_sample" not in default
    assert (scale, step) == (opt_scale, opt_step)
    assert step == int(auxiliary)
    torch.testing.assert_close(default["loss"], optin["loss"], rtol=0, atol=0)
    for key in default:
        torch.testing.assert_close(default[key], optin[key], rtol=0, atol=0)
    grad_default = torch.autograd.grad(default["loss"], pred, retain_graph=True)[0]
    grad_optin = torch.autograd.grad(optin["loss"], pred, retain_graph=True)[0]
    torch.testing.assert_close(grad_default, grad_optin, rtol=0, atol=0)
    assert optin["loss_action_per_sample"].shape == (2,)
    assert optin["loss_action_per_sample"].requires_grad
    # Row loss must retain all auxiliaries with the shared, warmed-up scale.
    expected = []
    for row in range(2):
        row_args = dict(args)
        for key in ("pred_velocity", "target_velocity", "action_mask", "noisy_trajectory", "clean_actions", "t"):
            row_args[key] = args[key][row:row + 1]
        row_args["config"] = SimpleNamespace(**vars(args["config"]), flow_matching_padding_mode="valid_only")
        row_args.update(training=False,
                        abs_loss_scale=float(optin["abs_loss_effective_scale"]))
        expected.append(compute_flow_matching_action_losses(**row_args)[0]["loss"])
    torch.testing.assert_close(optin["loss_action_per_sample"], torch.stack(expected))


def test_per_decision_valid_elements_not_batch_element_weighting():
    pred = torch.ones(2, 3, 4, requires_grad=True)
    with torch.no_grad():
        pred[1] = 2
    args = _loss_args(pred)
    outputs, _, _ = compute_flow_matching_action_losses(**args, return_loss_per_sample=True)
    torch.testing.assert_close(outputs["loss_action_per_sample"], torch.tensor([1., 4.]))
    outputs["loss_action_per_sample"].mean().backward()
    assert torch.count_nonzero(pred.grad[0, :, 1:]) == 0
    assert pred.grad[0, :, 0].abs().sum() > 0


@pytest.mark.parametrize("with_memory", [False, True])
def test_live_output_flags_cross_core_and_generator(with_memory):
    core, wrapper = ActionFlowCore, ActionFlowGenerator
    flags = {"return_pred_velocity": True, "return_loss_per_sample": True}
    if with_memory:
        flags.update(memory_state=object(), memory_active_mask=torch.ones(1, dtype=torch.bool),
                     memory_temporal_position=torch.zeros(1, dtype=torch.long), memory_create_graph=False)
    model = SimpleNamespace(stream_capabilities=SimpleNamespace(supports_stateful_policy=with_memory))
    forwarded = core._generator_forward_kwargs(model, flags)
    live = torch.ones(1, 2, 3, requires_grad=True)

    def flow_model(**kwargs):
        assert kwargs["return_pred_velocity"] is True
        assert kwargs["return_loss_per_sample"] is True
        return {"pred_velocity": live, "loss_action_per_sample": live.sum((1, 2))}

    outputs = wrapper.forward(SimpleNamespace(flow_model=flow_model), condition=BatchFeature({}),
                              images=None, action_input=BatchFeature({}), **forwarded)
    assert outputs["pred_velocity"] is live
    assert outputs["loss_action_per_sample"].requires_grad
    assert ActionFlowCore._generator_forward_kwargs(SimpleNamespace(stream_capabilities=SimpleNamespace(supports_stateful_policy=False)), {}) == {}


def test_ttt_eval_inner_update_and_live_training_outputs():
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    assert not hasattr(LayerwiseModel, "ingest_demonstration")
    torch.manual_seed(17)
    flow = _flow()
    _install_toy_flow_paths(flow)
    state, active, position = _context_inputs(flow, batch_size=2)
    kwargs = dict(
        condition=BatchFeature({"pi_und_context": BatchFeature({
            "inputs_embeds": torch.zeros(2, 2, 4),
            "und_pad_mask": torch.ones(2, 2, dtype=torch.bool),
            "position_ids": torch.tensor([[0, 1], [0, 1]]),
        })}),
        observation=BatchFeature({}),
        action_input=BatchFeature({"state": torch.zeros(2, 1, 2), "action": torch.ones(2, 3, 2),
                                   "action_mask": torch.ones(2, 3, 2, dtype=torch.bool)}),
        noise=torch.zeros(2, 3, 2), time=torch.full((2,), 0.5),
        memory_state=state, memory_active_mask=active, memory_temporal_position=position,
    )
    outputs = flow(**kwargs, memory_create_graph=True, return_pred_velocity=True, return_loss_per_sample=True)
    assert outputs["pred_velocity"].requires_grad
    outputs["loss_action_per_sample"].sum().backward()
    assert any(parameter.grad is not None and torch.any(parameter.grad != 0)
               for layer in flow.generator_memory.layers for parameter in layer.parameters())
    flow.zero_grad(set_to_none=True)
    flow.eval()
    with torch.no_grad():
        evaluation = flow(**kwargs, memory_create_graph=False, return_pred_velocity=True, return_loss_per_sample=True)
    assert not evaluation["pred_velocity"].requires_grad
    assert all(parameter.grad is None for parameter in flow.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(
        _fast_state_tensors(state), _fast_state_tensors(evaluation["memory_state"]), strict=True))
    assert all(not tensor.requires_grad for tensor in _fast_state_tensors(evaluation["memory_state"]))
    assert not hasattr(flow, "ingest_demonstration")
    assert not hasattr(state, "detached_with_gradient_anchor")


def test_tiny_actual_layerwise_teacher_student_episode_kd_and_checkpoint_isolation():
    import io
    from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
    from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig
    from enactive.modeling.models.layerwise.model import LayerwiseModel
    from enactive.modeling.models.layerwise.sequence_training import EpisodeSequenceBackwardAdapter
    from tools.ci.test_layerwise_generator_memory_checkpoint import _tiny_action_flow_generator_memory, _tiny_b2_t2_sequence_batch

    torch.manual_seed(51)
    student = LayerwiseModel(_tiny_action_flow_generator_memory())
    student.configure_training(ModelTrainingPolicy(
        tune_understander=False, tune_generator=False, tune_bridge=False, train_architecture="memory_only",
    ))
    teacher_config = _tiny_action_flow_generator_memory().to_dict()
    teacher_config.pop("generator_memory")
    teacher_config["generator_core"] = "action_flow"
    teacher = LayerwiseModel(ActionFlowConfig(**teacher_config))
    adapter = EpisodeSequenceBackwardAdapter(teacher=teacher, distillation_weight=0.3)
    batch = _tiny_b2_t2_sequence_batch()
    batch.update(compute_lm_loss=False, run_generator=True, sequence_tbptt_segment_length=1)
    batch["teacher_sequence_steps"] = [dict(step) for step in batch["sequence_steps"]]
    # Distinct Teacher context exercises the actual VLM + action generator, not
    # only a fake velocity endpoint. Visual view ownership has separate tests.
    for step in batch["teacher_sequence_steps"]:
        step["input_ids"] = torch.tensor([[1, 2, 5], [3, 4, 6]])
        step["attention_mask"] = torch.ones(2, 3, dtype=torch.long)
    paired_queries = []

    def forward(step):
        paired_queries.append((step["noise"], step["time"]))
        outputs = student(**step)
        return outputs["loss"], outputs

    def teacher_forward(model, step, *, noise, time):
        assert paired_queries[-1][0] is noise and paired_queries[-1][1] is time
        return model(**step, noise=noise, time=time, return_pred_velocity=True, compute_lm_loss=False)

    result = adapter(model=student, inputs=batch, forward_step=forward,
                     backward_fragment=lambda loss, **kwargs: loss.backward(), teacher_forward=teacher_forward)
    assert torch.isfinite(result["loss"]) and result["loss_distillation"] > 0
    assert result["metric_backward_fragments"] == 2
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in teacher.parameters())
    grads = [parameter.grad for name, parameter in student.named_parameters() if "generator_memory" in name]
    assert any(grad is not None and torch.any(grad != 0) for grad in grads)
    assert all(torch.isfinite(grad).all() for grad in grads if grad is not None)
    saved = student.state_dict()
    assert not any("teacher" in key or "fast_state" in key for key in saved)
    stream = io.BytesIO()
    torch.save(saved, stream)
    stream.seek(0)
    restored = LayerwiseModel(_tiny_action_flow_generator_memory())
    restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
    for name, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, saved[name], rtol=0, atol=0)
