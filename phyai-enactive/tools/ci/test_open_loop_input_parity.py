from __future__ import annotations

import logging
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import IterableDataset

from enactive.evaluation.open_loop.batch import build_batch_prompts, run_batch_inference
from enactive.evaluation.open_loop.single.inputs import _single_build_default_prompt
from enactive.evaluation.open_loop.single.inference import _single_get_action
from enactive.evaluation.open_loop.types import BatchSamples
from enactive.runtime.inference.common.model_modes import resolve_visual_memory_modes


class Processor:
    def __init__(self):
        self.texts = []

    def __call__(self, *, text, **kwargs):
        self.texts = list(text)
        ids = torch.tensor([[ord(c) for c in value] for value in text])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class Adapter:
    allow_summary = True
    processor_add_special_tokens = False

    def render_sample(self, *, instruction, summary_context, frames, **kwargs):
        text = instruction + "|" + summary_context
        return SimpleNamespace(full_text=text, user_text=text, images=frames, videos=[])

    def build_inference_inputs(self, *, default_builder, **kwargs):
        return default_builder()


def test_single_and_batch_prompts_retain_each_samples_summary(monkeypatch):
    processor = Processor()
    prompt = SimpleNamespace(format_summary_context=lambda text: "progress=" + text)
    monkeypatch.setattr("enactive.evaluation.open_loop.single.inputs.load_prompt_module", lambda _: prompt)
    rt = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace()),
        processor=processor,
        prompt_adapter=Adapter(),
        device="cpu",
        state_input_mode="gen",
        context_sub_mode=None,
    )
    batch = {"cot_summary_contexts": ["first", "later"], "action_input": {"state": torch.zeros(2, 1, 4)}}
    samples = BatchSamples([[], []], [[], []], ["go", "go"], [None, None], [])
    batch_inputs, _, _ = build_batch_prompts(rt, {}, prompt, batch, samples, 2, 1)
    assert processor.texts == ["go|progress=first", "go|progress=later"]
    sample = SimpleNamespace(
        pil_videos=[], pil_generator=[], instruction="go", gt_goal_str=None, num_understander_frames=1
    )
    _, single_inputs, _, _, text = _single_build_default_prompt(rt, SimpleNamespace(prompt_path="test"), batch, sample)
    assert text == samples.eval_user_texts[0]
    torch.testing.assert_close(single_inputs["input_ids"][0], batch_inputs["input_ids"][0])


@pytest.mark.parametrize("tokenizer_attached", [False, True])
def test_single_and_batch_forward_identical_history_conditioning(tokenizer_attached):
    calls = []

    def get_action(**kwargs):
        calls.append(kwargs)
        return {"action_pred": torch.zeros(kwargs["input_ids"].shape[0], 2, 4), "raw_text": "goal"}

    model = SimpleNamespace(
        get_action=get_action, get_action_tokenizer=lambda: object() if tokenizer_attached else None
    )
    rt = SimpleNamespace(
        model=model,
        processor=SimpleNamespace(),
        device="cpu",
        normalizer=None,
        logger=None,
        generator_prompt_only=False,
        infer_generate=True,
        inject_rel_pose_generator=False,
    )
    batch = {
        "generator_images": torch.zeros(2, 1, 3, 2, 2),
        "action_input": {"past_actions": torch.arange(16).reshape(2, 2, 4)},
        "prompt_input_ids": torch.ones(2, 2, dtype=torch.long),
        "prompt_attention_mask": torch.ones(2, 2),
    }
    inputs = {"input_ids": torch.ones(2, 3, dtype=torch.long), "attention_mask": torch.ones(2, 3)}
    modes = resolve_visual_memory_modes(SimpleNamespace())
    sample = SimpleNamespace(
        generator_images=batch["generator_images"][:1],
        action_input={"past_actions": batch["action_input"]["past_actions"][:1]},
        generator_state=None,
        understander_state=None,
    )
    _single_get_action(
        rt,
        SimpleNamespace(num_inference_steps=4, action_dim=4),
        batch,
        sample,
        None,
        {k: v[:1] for k, v in inputs.items()},
        {},
        modes,
    )
    run_batch_inference(rt, {}, None, batch, None, inputs, {}, modes, 2, num_inference_steps=4, action_dim=4)
    single, batched = calls
    assert single.keys() == batched.keys()
    torch.testing.assert_close(single["action_input"]["past_actions"], batched["action_input"]["past_actions"][:1])
    if tokenizer_attached:
        torch.testing.assert_close(single["past_actions"], batched["past_actions"][:1])
    else:
        assert single["past_actions"] is None and batched["past_actions"] is None
    torch.testing.assert_close(single["prompt_input_ids"], batched["prompt_input_ids"][:1])


def test_mixed_task_batch_and_single_use_the_same_frozen_physical_scale(tmp_path):
    import json
    from enactive.core.common.navigation_normalization import NavigationNormalization
    from enactive.evaluation.open_loop.batch import _accumulate_batch_metrics, denormalize_batch_outputs
    from enactive.runtime.inference.navigation.normalization import NavigationNormalizers
    from tools.ci.test_open_loop_metrics_contract import _stats
    from tools.ci.test_task_navigation_normalization import pair

    table = NavigationNormalization((("vln", pair()), ("tracking", pair(yaw=7))))
    (tmp_path / "checkpoint_manifest.json").write_text(json.dumps({"normalization_file": "normalization.json"}))
    (tmp_path / "normalization.json").write_text(json.dumps(table.to_dict()))
    registry = NavigationNormalizers(tmp_path)
    calls = []

    def get_action(**kwargs):
        calls.append(kwargs)
        return {"action_pred": torch.ones(kwargs["input_ids"].shape[0], 16, 4)}

    rt = SimpleNamespace(model=SimpleNamespace(get_action=get_action, get_action_tokenizer=lambda: object()),
        processor=SimpleNamespace(), device="cpu", normalizer=registry, logger=None,
        generator_prompt_only=False, infer_generate=False, inject_rel_pose_generator=False)
    history = torch.ones(2, 8, 4)
    action_input = {"navigation_task": ["vln", "tracking"], "normalization_task": ["vln", "tracking"],
                    "past_actions": history, "action": torch.ones(2, 16, 4)}
    batch = {"generator_images": torch.zeros(2, 1, 3, 2, 2), "action_input": action_input,
             "eval_action_reference": action_input["action"]}
    inputs = {"input_ids": torch.ones(2, 1, dtype=torch.long), "attention_mask": torch.ones(2, 1)}
    modes = resolve_visual_memory_modes(SimpleNamespace())
    inf = run_batch_inference(rt, {}, None, batch, None, inputs, {}, modes, 2,
                             num_inference_steps=4, action_dim=4)
    physical = denormalize_batch_outputs(rt, inf, action_dim=4)
    assert physical["pred_denorm_np"][:, 0, 3].tolist() == [100., 7.]
    for index in range(2):
        sample = SimpleNamespace(generator_images=batch["generator_images"][index:index + 1],
            action_input={key: value[index:index + 1] for key, value in action_input.items()},
            generator_state=None, understander_state=None)
        one = _single_get_action(rt, SimpleNamespace(num_inference_steps=4, action_dim=4), batch, sample,
                                None, {key: value[index:index + 1] for key, value in inputs.items()}, {}, modes)
        decoded = one.normalizer.denormalize_action_pred(one.action_pred_full)
        torch.testing.assert_close(decoded[0], torch.as_tensor(physical["pred_denorm_np"][index]).double())
        assert one.normalizer.for_index(0).selection == inf.normalizer.for_index(index).selection
    assert rt.normalizer is registry
    action_input["normalization_task"] = ["tracking", "vln"]
    with pytest.raises(ValueError, match="different normalization tasks"):
        run_batch_inference(rt, {}, None, batch, None, inputs, {}, modes, 2,
                            num_inference_steps=4, action_dim=4)

    action_input.update(navigation_task=[None, "tracking"], normalization_task=[None, "tracking"])
    batch["eval_action_targets"] = (False, True)
    inf = run_batch_inference(rt, {}, None, batch, None, inputs, {}, modes, 2,
                             num_inference_steps=4, action_dim=4)
    physical = denormalize_batch_outputs(rt, inf, action_dim=4)
    rt.trajectory_representation = "step_delta"
    stats, logs = _stats(), []
    samples = BatchSamples([[], []], [[], []], ["Question", "Track"], [None, None], [])
    _accumulate_batch_metrics(rt, {}, str(tmp_path), False, [7, 8], samples, inf, physical, stats, logs)
    assert [row["real_idx"] for row in logs] == [8]
    assert stats["fde"] == [0.0]

    batch["eval_action_targets"] = (False, False)
    inf = run_batch_inference(rt, {}, None, batch, None, inputs, {}, modes, 2,
                             num_inference_steps=4, action_dim=4)
    physical = denormalize_batch_outputs(rt, inf, action_dim=4)
    assert physical["gt_denorm_np"] is None


def test_open_loop_preserves_genuine_targets_across_loss_masking():
    from enactive.evaluation.open_loop.collator import OpenLoopCollator
    from enactive.evaluation.open_loop.single.inputs import _single_prepare_sample
    from enactive.training.sft.collator_deferred import prepare_deferred_collation

    images = torch.zeros(1, 1, 3, 8, 8, dtype=torch.uint8)
    observation = {
        "understander_images": images,
        "generator_images": images,
        "instruction": "Go",
        "world_state_m": {
            "generator_state": torch.tensor([100.0, 0.0, 0.0, 0.0]),
            "understander_state": torch.tensor([100.25, 0.0, 0.0, 0.0]),
        },
    }
    target = {
        "state": torch.zeros(1, 1, 4),
        "action": torch.zeros(1, 2, 4),
        "action_mask": torch.ones(1, 2, 4),
        "embodiment_id": torch.zeros(1, dtype=torch.long),
    }
    target["action"][0, 0, 0] = 0.199998
    rows = [
        {**observation, "action_input": target},
        {**observation, "lm_only": True, "assistant_response": "A picture."},
        {**observation, "action_input": {**target, "action_mask": torch.zeros_like(target["action_mask"])}},
    ]
    prompt = Path(__file__).resolve().parents[2] / "scripts/configs/prompts/nothink.py"
    collator = OpenLoopCollator(
        None, prompt_path=prompt, defer_to_model_device=True,
        action_targets_enabled=False, vqa_action_input_shape=(4, 2, 4), target_dtype=torch.bfloat16,
    )
    batch = prepare_deferred_collation(collator.for_worker()(rows), collator=collator, device=torch.device("cpu"))
    assert batch["eval_action_targets"] == (True, False, False)
    assert torch.count_nonzero(batch["action_input"]["action_mask"]) == 0
    assert batch["action_input"]["action"][0, 0, 0].item() > 0.2
    assert batch["world_state_m"]["understander_state"][0, 0].item() == 100.0

    def get_action(**kwargs):
        assert kwargs["understander_state"].dtype == torch.bfloat16
        assert kwargs["understander_state"][0, 0].item() == 100.0
        return {"action_pred": torch.zeros(3, 2, 4)}

    inputs = {"input_ids": torch.ones(3, 1, dtype=torch.long), "attention_mask": torch.ones(3, 1)}
    modes = resolve_visual_memory_modes(SimpleNamespace())
    runtime = SimpleNamespace(
        model=SimpleNamespace(get_action=get_action, get_action_tokenizer=lambda: None),
        device="cpu", normalizer=None, logger=None, processor=None,
        inject_rel_pose_generator=False, generator_prompt_only=False, infer_generate=False,
    )
    inference = run_batch_inference(runtime, {}, None, batch, None, inputs, {}, modes, 3,
                                    num_inference_steps=1, action_dim=4)
    torch.testing.assert_close(inference.gt_action_normalized[:1], target["action"], atol=0, rtol=0)
    assert inference.b_understander_state[0, 0].item() == 100.25
    assert inference.b_generator_state[0, 0].item() == 100.0

    single_batch = collator.prepare_on_device(rows[:1], device=torch.device("cpu"))
    sample = _single_prepare_sample(SimpleNamespace(device="cpu"), single_batch)
    torch.testing.assert_close(sample.gt_action_normalized, target["action"], atol=0, rtol=0)
    assert sample.understander_state.dtype == torch.float32
    assert sample.understander_state[0, 0].item() == 100.25


@pytest.mark.parametrize("sample_ids", [[], [8]])
def test_single_open_loop_reports_undefined_action_metrics(tmp_path, sample_ids):
    from enactive.evaluation.open_loop.single.metrics import _single_compute_metrics, _single_write_final_summary
    from enactive.evaluation.open_loop.single.runtime import _single_init_metrics

    st = SimpleNamespace(
        model_path="policy", metadata_config_path="data.yaml", eval_dataset_path="", seed=42, enable_summary=False,
    )
    rt = SimpleNamespace(infer_generate=False, runtime_context_mix="none=1.0", visual_memory_history_resolution={})
    path, stats, summary, has_text = _single_init_metrics(st, rt, str(tmp_path), sample_count=len(sample_ids))
    for sample_id in sample_ids:
        sample = SimpleNamespace(gt_action_normalized=None)
        assert _single_compute_metrics(rt, st, stats, [], sample, None, sample_id, has_text) is None
    _single_write_final_summary(rt, st, stats, [], summary, path, has_text)
    report = Path(path).read_text()
    assert "FINAL EVALUATION SUMMARY  (Total: 0" in report
    assert re.search(r"^\s*ADE\s+N/A", report, re.MULTILINE)
    assert re.search(r"^\s*Traj Endpoint \(<20cm\)\s+N/A", report, re.MULTILINE)
    if sample_ids:
        assert "Samples without scorable action targets (1): [8]" in report


def test_single_open_loop_reports_undefined_goal_metrics_with_scored_trajectory(tmp_path):
    from enactive.evaluation.open_loop.metrics import compute_open_loop_sample_metrics, record_open_loop_sample_metrics
    from enactive.evaluation.open_loop.single.metrics import _single_write_final_summary
    from enactive.evaluation.open_loop.single.runtime import _single_init_metrics

    st = SimpleNamespace(
        model_path="policy", metadata_config_path="data.yaml", eval_dataset_path="", seed=42, enable_summary=False,
    )
    rt = SimpleNamespace(infer_generate=True, runtime_context_mix="cot_only=1.0", visual_memory_history_resolution={})
    path, stats, summary, has_text = _single_init_metrics(st, rt, str(tmp_path), sample_count=1)
    trajectory = np.zeros((2, 4))
    metrics = compute_open_loop_sample_metrics(
        pred_traj=trajectory, gt_traj=trajectory, trajectory_representation="step_delta",
        predicted_goal_text=None, gt_goal_text=None, instruction="Stop", sample_id=0, enable_text_metrics=has_text,
    )
    record_open_loop_sample_metrics(stats, metrics, enable_text_metrics=has_text)
    _single_write_final_summary(rt, st, stats, [metrics.geometry_bucket], summary, path, has_text)
    report = Path(path).read_text(encoding="utf-8")
    assert re.search(r"^\s*ADE\s+0\.0000 m", report, re.MULTILINE)
    assert re.search(r"^\s*\[Text\]Goal Distance Error\s+N/A", report, re.MULTILINE)
    assert re.search(r"^\s*\[Text\]Goal Success \(<20cm\)\s+N/A", report, re.MULTILINE)
    assert re.search(r"^\s*\[Text\]Goal Reaching Rate\s+N/A", report, re.MULTILINE)


@pytest.mark.parametrize("count", [0, 1])
def test_single_open_loop_reads_only_the_selected_stream_prefix(count):
    from torch.utils.data import DataLoader, IterableDataset

    from enactive.evaluation.open_loop.single.runtime import _single_select_test_loader

    reads = []

    class Stream(IterableDataset):
        def __len__(self):
            return 2

        def __iter__(self):
            for index in range(len(self)):
                reads.append(index)
                yield index

    st = SimpleNamespace(num_test_samples=count, sample_indices=None, seed=42)
    indices, selected = _single_select_test_loader(st, DataLoader(Stream(), batch_size=1))
    assert [batch.item() for batch in selected] == indices == reads == list(range(count))


class _EvalStreamWithUnreadableTail(IterableDataset):
    def __init__(self, readable_count):
        self.readable_count = readable_count

    def __len__(self):
        return 4

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        if worker is not None and worker.num_workers > 1:
            rows = range(self.readable_count)
            start = len(rows) * worker.id // worker.num_workers
            stop = len(rows) * (worker.id + 1) // worker.num_workers
            for index in rows[start:stop]:
                yield {"sample_meta": {"index": index}}
            return
        for index in range(self.readable_count):
            yield {"sample_meta": {"index": index}}
        raise AssertionError("batch loader read an unselected sample")


@pytest.mark.parametrize(
    ("num_workers", "rank", "world_size", "count"),
    [(0, 0, 1, 0), (0, 0, 1, 3), (1, 0, 1, 3), (0, 0, 2, 3), (0, 1, 2, 2),
     (0, 1, 2, 1), (1, 1, 2, 3), (2, 1, 2, 3)],
)
def test_batch_open_loop_reads_the_assigned_stream_prefix(monkeypatch, tmp_path, num_workers, rank, world_size, count):
    from enactive.core.prompt.config import load_prompt_adapter
    from enactive.data import vla
    from enactive.evaluation.open_loop.batch import build_batch_worker_dataloader

    assigned = list(range(count))[rank::world_size]
    readable_count = 4 if num_workers > 1 else (assigned[-1] + 1 if assigned else 0)
    stream_order = [0, 2, 1, 3] if num_workers > 1 else list(range(4))
    expected = [stream_order[index] for index in assigned]
    dataset = _EvalStreamWithUnreadableTail(readable_count)
    build_arguments = []

    def build_data(**kwargs):
        training_args = kwargs["training_args"]
        assert kwargs["config_data"] == {"action_horizon": 4}
        build_arguments.append((
            kwargs["rank"], kwargs["world_size"], training_args.per_device_train_batch_size, training_args.seed,
        ))
        return SimpleNamespace(train_dataset=dataset, data_kind="trajectory")

    monkeypatch.setattr(vla, "build_vla_data", build_data)
    monkeypatch.setattr(vla, "load_vla_transform_metadata", lambda _path: None)
    prompt = Path(__file__).resolve().parents[2] / "scripts/configs/prompts/nothink.py"
    data_config = tmp_path / "data.yaml"
    config = dict(
        model_path=str(tmp_path), metadata_path=str(tmp_path / "metadata.json"),
        metadata_config_path=str(data_config), dataset_backend="auto", streaming_dataset=True, seed=73,
        resolved_dataset_config={"action_horizon": 4},
        batch_size_per_gpu=2, dataloader_num_workers=num_workers, keep_gt_goal_texts=False, prompt_path=str(prompt),
    )
    runtime = SimpleNamespace(
        logger=logging.getLogger(__name__), model=SimpleNamespace(config=SimpleNamespace()),
        processor=None, normalizer=None, resolved_understander_memory_size=2, trajectory_representation="step_delta",
        inject_rel_pose_generator=False, prompt_adapter=load_prompt_adapter(prompt), generator_prompt_only=False,
        runtime_context_mix="none=1.0", state_input_mode="gen",
    )

    loader, _ = build_batch_worker_dataloader(
        config, runtime, rank, world_size, assigned,
        torch_dtype=torch.float32, memory_size=2, memory_step=1, goal_step=4,
    )

    assert [[row["index"] for row in batch["sample_meta"]] for batch in loader] == [
        expected[offset:offset + 2] for offset in range(0, len(expected), 2)
    ]
    assert build_arguments == [(0, 1, 1, 73)]


def test_single_open_loop_plot_records_only_current_samples(tmp_path):
    from enactive.evaluation.open_loop.metrics import compute_open_loop_sample_metrics
    from enactive.evaluation.open_loop.single.plotting import _single_plot_sample
    from enactive.evaluation.open_loop.single.runtime import _single_init_metrics

    st = SimpleNamespace(
        model_path="policy", metadata_config_path="data.yaml", eval_dataset_path="", seed=42, enable_summary=False,
    )
    rt = SimpleNamespace(
        model=SimpleNamespace(), trajectory_representation="chunk_anchor",
        visual_memory_history_resolution={}, infer_generate=False,
    )
    sample = SimpleNamespace(
        pil_generator=[], pil_videos=[Image.new("RGB", (8, 8))], past_actions_t=None,
        understander_state=torch.tensor([[1.0, 0.0, 0.0, 90.0]]),
        generator_state=torch.tensor([[1.0, 0.0, 0.0, 90.0]]),
        gt_goal_str=None, instruction="Track",
    )
    target = np.array([[0.2, 0.0, 0.0, 0.0]])
    metrics = compute_open_loop_sample_metrics(
        pred_traj=target, gt_traj=target, trajectory_representation=rt.trajectory_representation,
        predicted_goal_text=None, gt_goal_text=None, instruction=sample.instruction,
        sample_id=0, enable_text_metrics=False,
    )
    inf = SimpleNamespace(predicted_understander_goal=None)
    for sample_id in (0, 1):
        path, *_ = _single_init_metrics(st, rt, str(tmp_path), sample_count=1)
        _single_plot_sample(rt, st, str(tmp_path), sample_id, sample, inf, metrics, "Track", None, None)
    report = Path(path).read_text()
    assert "Visualization (Sample 0)" not in report
    assert "Visualization (Sample 1): sample_0001.png" in report
    assert sorted(path.name for path in tmp_path.glob("*.png")) == ["sample_0000.png", "sample_0001.png"]
