import pytest
import torch

from enactive.training.sft.collator_helpers import select_batch_budget_keep_indices
from enactive.training.sft.vla_collator import _BatchMemoryBudgetDrop, VLACoTrainDataCollator


def _collator(*, allow_action_drop: bool, min_action_samples: int = 15):
    collator = object.__new__(VLACoTrainDataCollator)
    collator.batch_memory_budget_min_samples = 1
    collator.batch_memory_budget_min_action_samples = min_action_samples
    collator.batch_memory_budget_allow_action_drop = allow_action_drop
    collator.batch_memory_budget_policy = "drop"
    collator.batch_memory_budget_max_cost = 0
    collator.batch_memory_budget_max_padded_input_tokens = 700
    collator.batch_memory_budget_dump_decoded_chars = 0
    collator.batch_memory_budget_dump_dir = None
    collator._batch_memory_budget_drop_in_progress = False
    collator._context_sub_modes_override = None
    collator.consume_generator_images = True
    return collator


def _record(tokens: int, *, action: bool) -> dict:
    return {
        "input_tokens": tokens,
        "prompt_tokens": tokens,
        "has_action_supervision": action,
        "is_vqa_or_lm_only": not action,
    }


def _select(collator, records, *, max_cost: int, max_padded_input_tokens: int):
    return select_batch_budget_keep_indices(
        records,
        max_cost=max_cost,
        max_padded_input_tokens=max_padded_input_tokens,
        min_samples=collator.batch_memory_budget_min_samples,
        min_action_samples=collator.batch_memory_budget_min_action_samples,
        allow_action_drop=collator.batch_memory_budget_allow_action_drop,
    )


def test_padded_input_guard_drops_long_lm_sample() -> None:
    collator = _collator(allow_action_drop=False)
    records = [_record(600, action=True) for _ in range(15)] + [_record(1200, action=False)]

    keep, dropped, _ = _select(
        collator,
        records,
        max_cost=0,
        max_padded_input_tokens=700,
    )

    assert keep == list(range(15))
    assert dropped == [15]


def test_padded_input_guard_can_drop_only_surplus_action_sample() -> None:
    collator = _collator(allow_action_drop=True)
    records = [_record(600, action=True) for _ in range(15)] + [_record(1200, action=True)]

    keep, dropped, _ = _select(
        collator,
        records,
        max_cost=0,
        max_padded_input_tokens=700,
    )

    assert len(keep) == 15
    assert dropped == [15]
    assert sum(records[idx]["has_action_supervision"] for idx in keep) == 15


def test_padded_input_guard_does_not_drop_unrelated_sample_when_long_action_is_protected() -> None:
    collator = _collator(allow_action_drop=True)
    records = [_record(600, action=True) for _ in range(14)]
    records.extend([_record(1200, action=True), _record(500, action=False)])

    keep, dropped, _ = _select(
        collator,
        records,
        max_cost=0,
        max_padded_input_tokens=700,
    )

    assert keep == list(range(16))
    assert dropped == []


def test_padded_input_guard_keeps_exact_limit() -> None:
    collator = _collator(allow_action_drop=False)
    records = [_record(700, action=True) for _ in range(15)] + [_record(500, action=False)]

    keep, dropped, _ = _select(
        collator,
        records,
        max_cost=0,
        max_padded_input_tokens=700,
    )

    assert keep == list(range(16))
    assert dropped == []


def test_padded_input_guard_stops_after_one_surplus_action_drop() -> None:
    collator = _collator(allow_action_drop=True)
    records = [_record(600, action=True) for _ in range(14)]
    records.extend([_record(1200, action=True), _record(1100, action=True)])

    keep, dropped, _ = _select(
        collator,
        records,
        max_cost=0,
        max_padded_input_tokens=700,
    )

    assert len(keep) == 15
    assert len(dropped) == 1
    assert max(records[idx]["input_tokens"] for idx in keep) == 1100


def test_linear_cost_guard_still_drops_lm_sample() -> None:
    collator = _collator(allow_action_drop=False)
    records = [_record(600, action=True) for _ in range(15)] + [_record(2000, action=False)]

    keep, dropped, new_cost = _select(
        collator,
        records,
        max_cost=20_000,
        max_padded_input_tokens=0,
    )

    assert keep == list(range(15))
    assert dropped == [15]
    assert new_cost <= 20_000


def test_memory_budget_ignores_generator_frames_the_model_does_not_consume() -> None:
    collator = _collator(allow_action_drop=False)
    collator.consume_generator_images = False

    records = collator._batch_budget_sample_records(
        final_ids=[torch.ones(4, dtype=torch.long)],
        final_prompt_ids=[torch.ones(4, dtype=torch.long)],
        image_grid_rows=[[]],
        visual_memory_grid_rows=[[]],
        features=[{"generator_images": torch.zeros(1, 8, 3, 4, 4), "lm_only": True}],
        text_fulls=[""],
        text_prompts=[""],
    )

    assert records[0]["generator_frames"] == 0


def test_padded_guard_is_active_when_linear_cost_is_disabled() -> None:
    collator = _collator(allow_action_drop=False)
    record = collator._audit_batch_memory_budget(
        seqs={"input_ids": [torch.ones(700, dtype=torch.long)], "prompt_input_ids": []},
        inputs_full={},
        visual_memory_inputs=None,
        image_counts_per_sample=[0],
        visual_memory_sample_indices=[],
        features=[{}],
        text_fulls=[""],
        text_prompts=[""],
        context_sub_modes=None,
    )

    assert record is not None
    assert record["max_input_tokens"] == 700


def test_post_drop_retry_cannot_bypass_padded_guard() -> None:
    collator = _collator(allow_action_drop=False)
    collator._batch_memory_budget_drop_in_progress = True

    with pytest.raises(RuntimeError, match="post-drop invariant failed"):
        collator._audit_batch_memory_budget(
            seqs={"input_ids": [torch.ones(701, dtype=torch.long)], "prompt_input_ids": []},
            inputs_full={},
            visual_memory_inputs=None,
            image_counts_per_sample=[0],
            visual_memory_sample_indices=[],
            features=[{}],
            text_fulls=[""],
            text_prompts=[""],
            context_sub_modes=None,
        )


def test_expected_budget_drop_does_not_log_warning(caplog) -> None:
    collator = _collator(allow_action_drop=False, min_action_samples=0)
    records = [_record(600, action=True), _record(1200, action=False)]
    collator._batch_budget_sample_records = lambda **_: records

    with caplog.at_level("WARNING"), pytest.raises(_BatchMemoryBudgetDrop):
        collator._audit_batch_memory_budget(
            seqs={"input_ids": [torch.ones(600), torch.ones(1200)], "prompt_input_ids": []},
            inputs_full={},
            visual_memory_inputs=None,
            image_counts_per_sample=[0, 0],
            visual_memory_sample_indices=[],
            features=[{}, {"lm_only": True}],
            text_fulls=["", ""],
            text_prompts=["", ""],
            context_sub_modes=None,
        )

    assert not any("VLA batch memory budget exceeded" in record.message for record in caplog.records)


def test_context_sub_mode_override_avoids_resampling() -> None:
    class _ActionTokenizer:
        @staticmethod
        def encode_future(action):
            return [1, 2]

    collator = _collator(allow_action_drop=False)
    collator._apply_context_mix = True
    collator._action_tokenizer = _ActionTokenizer()
    collator._format_summary_only = None
    collator._context_sub_modes_override = [2, None]
    collator._sample_from_cumprobs = lambda _: pytest.fail("context mode was resampled")
    batch = {
        "action_input": {
            "action": torch.zeros(2, 16, 4),
            "action_mask": torch.ones(2, 16, dtype=torch.bool),
        }
    }

    _, _, _, modes = collator._select_context_mix_modes(
        [{}, {"lm_only": True}],
        batch,
        ["", ""],
        ["", ""],
        ["", ""],
        ["", ""],
        lm_label_mask=[False, True],
    )

    assert modes == [2, None]
    assert batch["context_sub_mode"].tolist() == [2, -1]


def test_context_mix_none_does_not_require_action_tokenizer() -> None:
    collator = _collator(allow_action_drop=False)
    collator._apply_context_mix = True
    collator._action_tokenizer = None
    collator._context_mix_cumprobs = [(1.0, "none")]
    collator._noncot_context_mix_cumprobs = [(1.0, "none")]
    collator._format_summary_only = None
    batch = {
        "action_input": {
            "action": torch.zeros(1, 16, 4),
            "action_mask": torch.ones(1, 16, dtype=torch.bool),
        }
    }

    future_codes, hist_codes, labels, modes = collator._select_context_mix_modes(
        [{}],
        batch,
        [""],
        [""],
        [""],
        [""],
        lm_label_mask=[False],
    )

    assert future_codes == [None]
    assert hist_codes is None
    assert labels == [False]
    assert modes == [3]
    assert batch["action_input"]["action_mask"].all()


def test_generator_visible_context_modes_preserve_base_labels_and_action_masks() -> None:
    class _ActionTokenizer:
        @staticmethod
        def encode_future(action):
            return [1, 2]

    collator = _collator(allow_action_drop=False)
    collator._apply_context_mix = True
    collator._action_tokenizer = _ActionTokenizer()
    collator._format_summary_only = None
    collator._context_sub_modes_override = [4, 5, 6]
    batch = {
        "action_input": {
            "action": torch.zeros(3, 16, 4),
            "action_mask": torch.ones(3, 16, dtype=torch.bool),
        }
    }

    future_codes, _, labels, modes = collator._select_context_mix_modes(
        [{}, {}, {}],
        batch,
        ["reason", "reason", "reason"],
        ["", "", ""],
        ["target", "target", "target"],
        ["", "", ""],
        lm_label_mask=[True, True, True],
    )

    assert modes == [4, 5, 6]
    assert labels == [True, True, False]
    assert future_codes == [None, [1, 2], [1, 2]]
    assert not batch["action_input"]["action_mask"][0].any()
    assert batch["action_input"]["action_mask"][1:].all()
    assert batch["gen_block_threshold"].tolist() == [2, 3, 3]
