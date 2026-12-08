"""Exercise builder gates and real collator Hist encoding without checkpoint IO."""

import ast
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from enactive.modeling.models.layerwise.components import resolve_generator_core_spec
from enactive.core.prompt.config import load_prompt_adapter
from enactive.core.prompt.context_mix import (
    CONTEXT_SAMPLE_MODES,
    context_mix_requires_future_tokens,
    context_mix_uses_only_none,
    parse_context_mix,
)
from enactive.training.sft.vla_collator import VLACoTrainDataCollator


PROMPT = "scripts/configs/prompts/cot_current4view_only.py"
BUILDER = Path(__file__).resolve().parents[2] / "enactive/training/sft/train_builder.py"


def _builder_gates(memory_type, mix, adapter):
    # Run the actual assignments, not a duplicate of the condition under test.
    tree = ast.parse(BUILDER.read_text())
    names = ("context_mix_needs_action_tokenizer", "action_tokenizer_enabled")
    scope = dict(
        prompt_adapter=adapter, parsed_context_mix=parse_context_mix(mix),
        context_mix_needs_future_tokens=context_mix_requires_future_tokens(parse_context_mix(mix)),
        context_mix_uses_only_none=context_mix_uses_only_none,
        model=resolve_generator_core_spec({"generator_core": "action_flow", "generator_memory": {"type": memory_type}}),
    )
    for name in names:
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(BUILDER), "exec"), scope)
    return scope


class _Processor:
    def __init__(self):
        self.vocab = {name: i + 10 for i, name in enumerate(
            ("<a0>", "<a1>", "<hs>", "<he>", "<hp>", "<fs>", "<fe>")
        )}
        self.tokenizer = SimpleNamespace(
            padding_side="left", unk_token_id=-1,
            convert_tokens_to_ids=self.vocab.__getitem__,
        )

    def apply_chat_template(self, conversation, **kwargs):
        return " ".join(
            item["text"] for message in conversation for item in message["content"]
            if item["type"] == "text"
        )

    def encode(self, text):
        return [self.vocab.get(piece, 1) for piece in re.findall(r"<[^>]+>|[^<]+", text)]


@pytest.mark.parametrize("memory_type", ["none", "ttt"])
@pytest.mark.parametrize("mix,mode", [
    ("none=1.0", "none"),
    ("cot_fut=0.35,fut_only=0.35,none=0.3", "none"),
    ("cot_fut=0.35,fut_only=0.35,none=0.3", "fut_only"),
])
def test_builder_to_collator_history_ids(memory_type, mix, mode):
    processor = _Processor()
    collator = VLACoTrainDataCollator(
        processor, prompt_path=PROMPT, context_mix=mix, include_goal_text_labels=False,
    )
    captured = []
    action_tokenizer = SimpleNamespace(
        special_token_names=["<a0>", "<a1>"],
        delimiter_names=dict(hist_start="<hs>", hist_end="<he>", hist_placeholder="<hp>",
                             fut_start="<fs>", fut_end="<fe>"),
        encode_hist=lambda values: captured.append(values.clone()) or [1, 0],
        encode_future=lambda values: [0],
    )
    scope = _builder_gates(memory_type, mix, load_prompt_adapter(PROMPT))
    assert scope["action_tokenizer_enabled"]
    scope.update(vla_collator=collator, action_tokenizer=action_tokenizer)
    # Exercise the actual collator attachment gate as well as creation eligibility.
    node = next(n for n in ast.walk(ast.parse(BUILDER.read_text()))
                if isinstance(n, ast.If) and isinstance(n.test, ast.Name)
                and n.test.id == "context_mix_needs_action_tokenizer")
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(BUILDER), "exec"), scope)
    collator.set_action_norm_stats(action_min=[-2.] * 4, action_max=[2.] * 4)
    collator._context_sub_modes_override = [CONTEXT_SAMPLE_MODES[mode]]
    batch = {"action_input": dict(action=torch.zeros(1, 16, 4),
                                  action_mask=torch.ones(1, 16, 4),
                                  state=torch.zeros(1, 1, 4),
                                  past_actions=torch.ones(1, 2, 4))}
    future, hist, labels, modes = collator._select_context_mix_modes(
        [{}], batch, [""], [""], [""], [""], lm_label_mask=[False],
    )
    assert hist == [[1, 0]]
    torch.testing.assert_close(captured[0], torch.full((2, 4), .5))
    texts = collator._build_prompt_texts(
        batch=batch, texts=["Go forward"], np_images=None, np_videos=None,
        np_video_seqs=None,
        np_current_view_images=[[np.zeros((4, 4, 3), dtype=np.uint8)] * 4],
        goal_texts=[""], features=[{}], hist_codes_per_sample=hist,
        sub_modes_per_sample=modes, per_sample_labels=labels,
    )
    sequences = collator._build_token_sequences(
        full_id_list=[processor.encode(texts[1][0])], prompt_id_list=None,
        per_sample_labels=labels, any_has_labels=False, geometry_marker_ids=[],
        cognitive_map_marker_ids=[], hist_codes_per_sample=hist,
        fut_codes_per_sample=future, im_end_id=99,
    )
    ids = sequences["input_ids"][0].tolist()
    start = ids.index(processor.vocab["<hs>"])
    assert ids[start:start + 4] == [processor.vocab[t] for t in ("<hs>", "<a1>", "<a0>", "<he>")]
    assert processor.vocab["<hp>"] not in ids
    assert batch["action_input"]["action_mask"].all()
    if mode == "none":
        assert future == [None]
        assert not batch["context_has_future_tokens"].any()
        assert not batch["context_lm_label_enabled"].any()
        assert (sequences["labels"][0] == -100).all()
        assert processor.vocab["<fs>"] not in ids
    else:
        assert future == [[0]]
        assert ids[-3:] == [processor.vocab[t] for t in ("<fs>", "<a0>", "<fe>")]


@pytest.mark.parametrize("mix,uses_hist,expected", [
    ("", True, False), ("none=1.0", False, False), ("fut_only=1.0", False, True),
])
def test_tokenizer_gates_preserve_disabled_history_and_future_only(mix, uses_hist, expected):
    scope = _builder_gates("none", mix, SimpleNamespace(uses_action_tokenizer=uses_hist))
    assert scope["context_mix_needs_action_tokenizer"] is expected
    assert scope["action_tokenizer_enabled"] is expected
