import pytest
import torch

from enactive.core.prompt import adapters


def context(**overrides):
    value = dict(processor=object(), batch_images=[[object()], []],
                 batch_video_seqs=[None, None], batch_visual_memory_video_seqs=[object()],
                 text_fulls=["go", "stop"], text_prompts=["go", "stop"],
                 any_has_labels=False, enable_prompt_only_branch_training=True,
                 processor_add_special_tokens=False)
    value.update(overrides)
    return value


@pytest.mark.parametrize("tensor_ids", [False, True])
@pytest.mark.parametrize("labels,prompt_only", [(False, True), (True, False)])
def test_identical_call_reuses_only_ids_with_independent_storage(tensor_ids, labels, prompt_only):
    calls = []
    full = {"input_ids": torch.tensor([[1, 2, 0], [0, 3, 4]]) if tensor_ids else [[1, 2, 0], [0, 3, 4]],
            "attention_mask": torch.tensor([[1, 1, 0], [0, 1, 1]]) if tensor_ids else [[1, 1, 0], [0, 1, 1]],
            "pixel_values": object()}
    memory = object()

    def processor(**kwargs):
        branch = "memory" if kwargs["text"] == [""] else "full"
        calls.append(branch)
        assert kwargs["padding"] is (branch == "full")
        if branch == "full":
            assert kwargs["add_special_tokens"] is False
        assert branch != "prompt"
        return full if branch == "full" else memory

    result, result_memory, prompt, counts = adapters.PromptAdapter._tokenize_processor_training_batch(
        **context(processor=processor, any_has_labels=labels, enable_prompt_only_branch_training=prompt_only))
    assert result is full and result_memory is memory
    assert calls == ["full", "memory"] and counts == [1, 0]
    assert prompt is not full["input_ids"]
    assert prompt == [[1, 2], [3, 4]]
    prompt[0][0] = 9
    assert int(full["input_ids"][0][0]) == 1
    full["input_ids"][1][0] = 8
    assert int(prompt[1][0]) == 3


def test_different_text_preserves_native_prompt_call():
    calls = []
    full = {"input_ids": [[1, 0], [2, 0]], "attention_mask": [[1, 0], [1, 0]]}
    prompt = {"input_ids": [[0, 3], [0, 4]], "attention_mask": [[0, 1], [0, 1]]}

    def processor(**kwargs):
        branch = "full" if kwargs["text"] == ["go assistant", "stop"] else "prompt"
        calls.append((branch, kwargs))
        return full if branch == "full" else prompt

    value = context(processor=processor, text_fulls=["go assistant", "stop"], batch_visual_memory_video_seqs=[])
    result, memory, ids, _ = adapters.PromptAdapter._tokenize_processor_training_batch(**value)
    assert result is full and memory is None and ids is prompt["input_ids"]
    assert [branch for branch, _ in calls] == ["full", "prompt"]
    assert calls[0][1]["images"] is calls[1][1]["images"]
    assert calls[0][1]["videos"] is calls[1][1]["videos"]
    assert calls[1][1]["text"] == value["text_prompts"]
    assert ids == [[3], [4]]


def test_no_prompt_requested_and_no_visuals():
    calls = []

    def processor(**kwargs):
        calls.append("full")
        assert kwargs["images"] is None and kwargs["videos"] is None
        return {"input_ids": [[1], [2]], "attention_mask": [[1], [1]]}

    value = context(processor=processor, batch_images=[[], []], batch_visual_memory_video_seqs=[],
                    any_has_labels=False, enable_prompt_only_branch_training=False)
    _, memory, ids, counts = adapters.PromptAdapter._tokenize_processor_training_batch(**value)
    assert ids is None and memory is None and counts == [0, 0] and calls == ["full"]


def test_required_processor_error_propagates():
    def processor(**kwargs):
        raise ValueError("native failure")
    with pytest.raises(ValueError, match="native failure"):
        adapters.PromptAdapter._tokenize_processor_training_batch(**context(processor=processor))
