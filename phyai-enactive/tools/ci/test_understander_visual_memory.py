"""Real multi-frame visual memory on the autoregressive action policy."""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch
from transformers import LogitsProcessor

from enactive.modeling.components.fast_tokenizer import create_action_tokenizer
from enactive.modeling.models.common.registry import load_enactive_model
from enactive.modeling.models.common.training_policy import ModelTrainingPolicy
from enactive.modeling.models.understander.config import UnderstanderConfig
from enactive.modeling.models.understander.model import UnderstanderModel
from tools.ci.test_layerwise_qwen35_adapter import native_video_vlm
from tools.ci.test_understander_model import _processor


BACKENDS = ["paligemma", "paligemma2", "gemma3", "qwen3_vl", "qwen3_5"]
VISUAL = {"type": "video_vit", "temporal_attention_every": 1, "temporal_attn_mode": "same_patch",
          "output_mode": "current_only", "cross_frame_bias_start": 0.0,
          "history": {"num_frames": 2, "views": ["base"], "sampling": {"mode": "latest"}}}


def _model_and_batch(backend_name, *, visual_memory=VISUAL, deepstack=False):
    torch.manual_seed(17)
    backend, source, ids, visual = native_video_vlm.__wrapped__(SimpleNamespace(param=backend_name))
    processor = _processor()
    processor.tokenizer.add_tokens([f"reserved_{index}" for index in range(128 - len(processor.tokenizer))])
    codec = create_action_tokenizer("pi_fast", action_dim=3, H_fut=4, K_hist=4)
    codec.add_tokens_to_tokenizer(processor.tokenizer)
    source.resize_token_embeddings(len(processor.tokenizer), mean_resizing=False)
    if deepstack:
        source.config.vision_config.deepstack_visual_indexes = [0]
        source = backend.model_class()(source.config)
    config = UnderstanderConfig(
        action_dim=3, action_horizon=4, action_token_max_length=64,
        understander_backend=backend_name, dtype="float32", visual_memory=visual_memory,
        vlm_config={"backend": backend_name, "vl_config": source.config.to_dict(),
                    "dtype": "float32", "attn_implementation": "eager"},
    )
    model = UnderstanderModel(config)
    model.understander.load_state_dict(source.state_dict(), strict=False)
    # The fixture tokenizer is only used for action coding; image tensors obey
    # each real native encoder's own contract and are not processor mocks.
    model.understander_processor = processor
    model.set_action_tokenizer(codec)
    batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids), **visual,
                 action_input={"action": torch.linspace(-.4, .4, 12).reshape(1, 4, 3),
                               "action_mask": torch.ones(1, 4, 3, dtype=torch.bool)})
    if backend_name.startswith("qwen"):
        batch["visual_memory_pixel_values_videos"] = torch.cat((torch.randn_like(visual["pixel_values"]), visual["pixel_values"]), dim=0)
        batch["visual_memory_video_grid_thw"] = torch.tensor([[2, 2, 2]])
    else:
        batch["visual_memory_pixel_values_videos"] = torch.stack((torch.randn_like(visual["pixel_values"]), visual["pixel_values"]), dim=1)
        batch["visual_memory_video_grid_thw"] = torch.tensor([[2, 2, 2]])
    return model, batch


def _changed_history(batch):
    altered = {**batch, "visual_memory_pixel_values_videos": batch["visual_memory_pixel_values_videos"].clone()}
    if altered["visual_memory_pixel_values_videos"].ndim == 2:
        altered["visual_memory_pixel_values_videos"][:4] = torch.randn_like(altered["visual_memory_pixel_values_videos"][:4]) * 3
    else:
        altered["visual_memory_pixel_values_videos"][:, 0] = torch.randn_like(altered["visual_memory_pixel_values_videos"][:, 0]) * 3
    return altered


def _force_codes(model, batch, monkeypatch):
    codec = model.get_action_tokenizer()
    tokenizer = model.understander_processor.tokenizer
    codes = codec.encode_future(batch["action_input"]["action"][0])
    expected = codec.codes_to_token_ids(codes, tokenizer) + [tokenizer.convert_tokens_to_ids(codec.delimiter_names["fut_end"])]
    original = model.understander.generate
    logits = []

    class ActionTokens(LogitsProcessor):
        def __init__(self, width):
            self.width = width

        def __call__(self, ids, scores):
            logits.append(scores.detach().clone())
            forced = torch.full_like(scores, -float("inf"))
            token = expected[ids.shape[1] - self.width]
            forced[:, token] = scores[:, token]
            return forced

    def generate(**kwargs):
        return original(**kwargs, logits_processor=[ActionTokens(kwargs["input_ids"].shape[1])])

    monkeypatch.setattr(model.understander, "generate", generate)
    return codes, logits


@pytest.mark.parametrize("backend", BACKENDS)
def test_video_history_trains_temporal_parameters_and_native_action_generation(backend, monkeypatch):
    model, batch = _model_and_batch(backend)
    model.configure_training(ModelTrainingPolicy(tune_understander=True, tune_generator=False, tune_bridge=False))
    output = model(**batch)
    altered = _changed_history(batch)
    assert not torch.equal(output["loss"], model(**altered)["loss"])
    output["loss"].backward()
    temporal = [parameter for name, parameter in model.named_parameters() if ".temporal_attn." in name]
    assert temporal and any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in temporal)
    model.eval()
    codes, logits = _force_codes(model, batch, monkeypatch)
    one = model.get_action(**{key: value for key, value in batch.items() if key != "action_input"})
    first_logits = logits[0].clone()
    logits.clear()
    model.get_action(**{key: value for key, value in altered.items() if key != "action_input"})
    assert not torch.equal(first_logits, logits[0])
    torch.testing.assert_close(one["action_pred_full"][0], model.get_action_tokenizer().decode_strict(codes, T=4), rtol=0, atol=0)


@pytest.mark.parametrize("backend,legacy_aliases", [
    *((backend, False) for backend in BACKENDS),
    pytest.param("paligemma", True, id="legacy-aliases"),
])
def test_video_history_checkpoint_and_training_setter_preserve_outputs(backend, legacy_aliases, tmp_path):
    model, batch = _model_and_batch(backend, visual_memory={"type": "native"})
    model.set_visual_memory_config(VISUAL)
    model.configure_training(ModelTrainingPolicy(tune_understander=True, tune_generator=False, tune_bridge=False))
    expected = model(**batch)["loss"].detach()
    model.save_pretrained(tmp_path)
    if legacy_aliases:
        config_path = tmp_path / "config.json"
        payload = json.loads(config_path.read_text())
        memory = payload["visual_memory"]
        payload["visual_memory_type"] = memory.pop("type")
        payload["video_vit_temporal_attn_mode"] = memory.pop("temporal_attn_mode")
        config_path.write_text(json.dumps(payload))
    loaded, info = load_enactive_model(str(tmp_path), torch_dtype=torch.float32, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    # Keep native fixture image tensors; the saved text vocabulary is unchanged.
    loaded.understander_processor = model.understander_processor
    torch.testing.assert_close(loaded(**batch)["loss"], expected, rtol=0, atol=0)
    assert loaded.config.visual_memory == model.config.visual_memory
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], tensor, rtol=0, atol=0)
    loaded(**batch)["loss"].backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for name, parameter in loaded.named_parameters() if ".temporal_attn." in name)


@pytest.mark.parametrize("backend", BACKENDS)
def test_native_visual_bridge_is_thread_local_nested_and_exception_safe(backend):
    model, batch = _model_and_batch(backend)
    model.eval()
    altered = _changed_history(batch)
    runtime = model.understander_runtime
    owner = runtime._native_visual_owner()
    method = owner.get_image_features
    arguments = (batch["pixel_values"], batch["image_grid_thw"]) if "image_grid_thw" in batch else (batch["pixel_values"],)
    def flatten(value):
        if torch.is_tensor(value):
            return value.reshape(-1)
        pieces = [flatten(item) for item in value if item is not None]
        return torch.cat(pieces) if pieces else torch.empty(0)
    native = flatten(method(*arguments)).detach()
    with runtime.native_visual_memory(**batch):
        expected = flatten(method(*arguments)).detach()
        with pytest.raises(RuntimeError, match="fixture interruption"):
            with runtime.native_visual_memory(**altered):
                raise RuntimeError("fixture interruption")
        torch.testing.assert_close(flatten(method(*arguments)), expected, rtol=0, atol=0)
    torch.testing.assert_close(flatten(method(*arguments)), native, rtol=0, atol=0)

    barrier = Barrier(2)
    def request(payload):
        with torch.no_grad(), runtime.native_visual_memory(**payload):
            barrier.wait(timeout=15)
            first = flatten(method(*arguments)).clone()
            barrier.wait(timeout=15)
            torch.testing.assert_close(flatten(method(*arguments)), first, rtol=0, atol=0)
            return first
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(request, batch), pool.submit(request, altered)
        one, two = a.result(), b.result()
    torch.testing.assert_close(one, expected, rtol=0, atol=0)
    assert not torch.equal(one, two)
    assert owner.get_image_features == method
    torch.testing.assert_close(flatten(method(*arguments)), native, rtol=0, atol=0)


def test_video_memory_preserves_qwen_deepstack_and_computes_history_once(monkeypatch):
    model, batch = _model_and_batch("qwen3_vl", deepstack=True)
    calls = []
    host = model.understander_runtime.visual_memory_host
    original_vision = host.video_vit_image_features
    def vision(*args, **kwargs):
        calls.append(1)
        return original_vision(*args, **kwargs)
    monkeypatch.setattr(host, "video_vit_image_features", vision)
    captured = []
    text_model = model.understander.model.language_model
    original = text_model.forward
    def forward(*args, **kwargs):
        if kwargs.get("deepstack_visual_embeds") is not None:
            captured.append(kwargs["deepstack_visual_embeds"])
        return original(*args, **kwargs)
    monkeypatch.setattr(text_model, "forward", forward)
    output = model(**batch)
    assert len(calls) == 1 and len(captured) == 1 and len(captured[0]) == 1
    output["loss"].backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for parameter in model.understander.model.visual.deepstack_merger_list[0].parameters())
    calls.clear()
    model.eval()
    _force_codes(model, batch, monkeypatch)
    model.get_action(**{key: value for key, value in batch.items() if key != "action_input"})
    assert len(calls) == 1


def test_understander_source_export_installs_video_memory_from_model_arguments(tmp_path):
    from transformers import PaliGemmaForConditionalGeneration
    from enactive.modeling.models.understander.init_export import prepare_init_export_contract
    from enactive.training.sft.args import CoTrainDataArguments, ModelArguments
    from enactive.core.checkpoint.training_init import validate_training_init
    from enactive.training.sft.args import ComponentExportArguments
    from enactive.modeling.models.understander.model import UnderstanderModel
    from tools.ci.test_understander_model import _vlm_config, _batch

    processor = _processor()
    source_model = PaliGemmaForConditionalGeneration(_vlm_config(len(processor.tokenizer)))
    source = tmp_path / "source"
    source_model.save_pretrained(source)
    processor.save_pretrained(source)
    prompt = tmp_path / "prompt.py"
    prompt.write_text("NUM_UNDERSTANDER_IMAGES = 1\n")
    model_args = ModelArguments(understander_backend="paligemma", state_input_mode="und", visual_memory=VISUAL)
    export_args = SimpleNamespace(**vars(model_args), **vars(ComponentExportArguments(vlm_path=str(source))))
    data_args = CoTrainDataArguments(prompt_path=str(prompt))
    kwargs, validation = prepare_init_export_contract(
        export_args, data_args, action_dim=3, action_horizon=4, torch_dtype=torch.float32,
    )
    path = UnderstanderModel.export_init_checkpoint(output_dir=str(tmp_path / "export"), **kwargs)
    model = load_enactive_model(path, torch_dtype=torch.float32)
    assert model.config.visual_memory == validation["expected_config_values"]["visual_memory"]
    for name, source_weight in source_model.state_dict().items():
        exported = model.understander.state_dict()[name]
        if exported.shape != source_weight.shape:
            exported = exported[:source_weight.shape[0]]
        torch.testing.assert_close(exported, source_weight, rtol=0, atol=0)
    batch = _batch()
    batch.update(visual_memory_pixel_values_videos=torch.stack((torch.randn_like(batch["pixel_values"]), batch["pixel_values"]), dim=1),
                 visual_memory_video_grid_thw=torch.tensor([[2, 2, 2]]))
    model.configure_training(ModelTrainingPolicy(tune_understander=True, tune_generator=False, tune_bridge=False))
    model(**batch)["loss"].backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for name, parameter in model.named_parameters() if ".temporal_attn." in name)
    snapshot = {name: (tmp_path / "export" / name).read_bytes() for name in ("config.json", "model.safetensors")}
    assert validate_training_init(path, {"model_type": "understander"}, {"action_horizon": 4}) == path
    restored = load_enactive_model(path, torch_dtype=torch.float32)
    assert restored.config.visual_memory == model.config.visual_memory
    for name, contents in snapshot.items():
        assert (tmp_path / "export" / name).read_bytes() == contents


@pytest.mark.parametrize("backend", BACKENDS)
def test_understander_default_video_memory_runs_temporal_training(backend):
    visual = {key: value for key, value in VISUAL.items() if key != "temporal_attn_mode"}
    model, batch = _model_and_batch(backend, visual_memory=visual)
    model.configure_training(ModelTrainingPolicy(tune_understander=True, tune_generator=False, tune_bridge=False))
    result = model(**batch)
    assert not torch.equal(result["loss"], model(**_changed_history(batch))["loss"])
    result["loss"].backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for name, parameter in model.named_parameters() if ".temporal_attn." in name)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("state_mode", ["gen", "both"])
def test_understander_video_memory_does_not_create_a_generator_state_route(backend, state_mode):
    with pytest.raises(ValueError, match="state_input_mode='und'"):
        UnderstanderConfig(understander_backend=backend, state_input_mode=state_mode, visual_memory=VISUAL)
