"""One VLM predicts discrete action chunks with a next-token objective."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from enactive.modeling.components.fast_tokenizer import load_action_tokenizer
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.common.lm_statistics import lm_statistics
from enactive.modeling.models.common.model_catalog import model_stream_capabilities
from enactive.modeling.models.understander.config import UnderstanderConfig, resolve_action_token_layout


class UnderstanderModel(EnactiveBase):
    config_class = UnderstanderConfig
    supports_gradient_checkpointing = True
    training_consumes_generator_images = False
    training_uses_common_action_tokenizer = True
    # Action loss comes from action_input even when text labels are absent.
    training_label_names = ()
    stream_capabilities = model_stream_capabilities("understander")

    def __init__(self, config: UnderstanderConfig):
        super().__init__(config)
        self._init_understander(config)
        self._init_understander_runtime(visual_memory=config.visual_memory)
        self.understander_runtime.enable_native_visual_memory()
        self.understander.config.output_hidden_states = False
        self._ensure_stream_modules(require_generator=False)
        if self.understander_processor is not None:
            self.understander_backend.prepare_processor_for_prompt(
                self.understander_processor, model_config=config,
            )
        checkpoint = getattr(config, "_name_or_path", "")
        if checkpoint:
            sidecar = Path(checkpoint) / "action_tokenizer_config.json"
            if sidecar.is_file():
                self.set_action_tokenizer(load_action_tokenizer(str(sidecar)))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        root = Path(pretrained_model_name_or_path)
        sidecar = root / "action_tokenizer_config.json"
        if not sidecar.is_file():
            raise ValueError("understander requires checkpoint-local action_tokenizer_config.json")
        payload = json.loads((root / "config.json").read_text())
        prompt = payload.get("prompt_path")
        if prompt and not (root / Path(prompt).name).is_file():
            raise ValueError("understander requires its checkpoint-local prompt recipe")
        return super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)

    def save_pretrained(self, save_directory, **kwargs):
        tokenizer = self.get_action_tokenizer()
        if tokenizer is None:
            raise ValueError("Attach the action tokenizer before saving an understander checkpoint")
        prompt = getattr(self.config, "prompt_path", None)
        prompt_content = None
        if prompt:
            explicit = Path(prompt)
            checkpoint_prompt = Path(getattr(self.config, "_name_or_path", "")) / explicit.name
            candidates = ((checkpoint_prompt, explicit) if explicit.parent == Path(".")
                          else (explicit, checkpoint_prompt))
            source = next((path for path in candidates if path.is_file()), None)
            if source is None:
                raise ValueError(f"Cannot save missing prompt recipe {prompt!r}")
            prompt_content = source.read_bytes()
        super().save_pretrained(save_directory, **kwargs)
        if kwargs.get("is_main_process", True):
            tokenizer.save_config(str(Path(save_directory) / "action_tokenizer_config.json"))
            if prompt_content is not None:
                (Path(save_directory) / Path(prompt).name).write_bytes(prompt_content)

    def set_action_tokenizer(self, tok):
        if int(tok.action_dim) != self.config.action_dim or int(tok.H_fut) != self.config.action_horizon:
            raise ValueError("Action tokenizer H/D must match the understander checkpoint")
        super().set_action_tokenizer(tok)

    def prepare_action_tokenizer_vocabulary(self, tok, tokenizer):
        """Keep imported token rows fixed; native models may add named tokens."""
        if self.config.action_token_layout is None:
            return tok.add_tokens_to_tokenizer(tokenizer)
        existing = self.get_action_tokenizer()
        if existing is not None and existing._get_config_dict() != tok._get_config_dict():
            raise ValueError("Explicit action token rows require the checkpoint's unchanged action codec")
        layout = resolve_action_token_layout(self.config, tok, tokenizer)
        vocabulary_size = self.understander.get_input_embeddings().num_embeddings
        if max(layout["code_token_ids"] + layout["prefix_token_ids"] + layout["suffix_token_ids"]) >= vocabulary_size:
            raise ValueError("Action token layout exceeds the checkpoint embedding vocabulary")
        return 0

    def resolve_action_dim(self) -> int:
        return int(self.config.action_dim)

    def shape_invariant_checkpoint_contract(self, config=None):
        selected = self.config.to_dict() if config is None else config
        if not isinstance(selected, dict):
            selected = selected.to_dict()
        return {key: selected[key] for key in (
            "action_dim", "action_horizon", "action_token_max_length", "state_input_mode", "action_token_layout",
        )}

    def count_lm_valid_tokens(self, batch):
        labels = batch.get("labels")
        if labels is None:
            return torch.zeros((), device=batch["input_ids"].device, dtype=torch.long)
        valid = batch["attention_mask"].bool()
        return sum((row[mask][1:] != -100).sum() for row, mask in zip(labels, valid, strict=True))

    def _training_sequences(self, input_ids, attention_mask, labels, action_input, *, run_action):
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("understander inputs require [batch, sequence] IDs and attention mask")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("Language labels must align with input_ids")
        tokenizer = self.get_action_tokenizer()
        processor = self.understander_processor
        if tokenizer is None or processor is None:
            raise ValueError("understander training requires its processor and action tokenizer")
        text_tokenizer = processor.tokenizer
        layout = resolve_action_token_layout(self.config, tokenizer, text_tokenizer)
        start = layout["prefix_token_ids"]
        end = layout["suffix_token_ids"]
        conditioned_prefix = layout["prefix_is_condition"]
        actions = None if action_input is None else action_input.get("action")
        if actions is not None:
            expected = (input_ids.shape[0], self.config.action_horizon, self.config.action_dim)
            if tuple(actions.shape) != expected:
                raise ValueError(f"Normalized action targets must have shape {expected}")
            mask = action_input.get("action_mask")
            mask = torch.ones_like(actions, dtype=torch.bool) if mask is None else mask.bool()
            if mask.shape != actions.shape:
                raise ValueError("action_mask must match the action target shape")
            if not torch.isfinite(actions[mask]).all():
                raise ValueError("Valid action targets must be finite")
            # FAST couples time/dimensions. Give masked scalars one committed
            # neutral value before coding; entirely masked samples have no target.
            actions = torch.where(mask, actions, 0.0)
        sequences, language_targets, action_targets, token_types = [], [], [], []
        for index in range(input_ids.shape[0]):
            keep = attention_mask[index].bool()
            prefix = input_ids[index][keep]
            if prefix.numel() == 0:
                raise ValueError("Every understander sample needs a nonempty prompt")
            language = torch.full_like(prefix, -100) if labels is None else labels[index][keep].clone()
            language[0] = -100
            token_type = (language != -100).long()
            targets = torch.full_like(prefix, -100)
            if run_action and actions is not None and bool(mask[index].any()):
                if bool((language != -100).any()):
                    raise ValueError("Use prompt-only action samples; text supervision belongs in LM-only samples")
                if self.config.action_token_layout is None and bool(
                    ((prefix == start[0]) | (prefix == end[0])).any()
                ):
                    raise ValueError("Action targets must not already appear in the conditioning prompt")
                if not conditioned_prefix and start and prefix[-len(start):].tolist() == start:
                    raise ValueError("This checkpoint generates the action prefix; the prompt must stop before it")
                codes = tokenizer.encode_future(actions[index].detach().float().cpu())
                suffix = tokenizer.codes_to_token_ids(
                    codes, text_tokenizer, code_token_ids=layout["code_token_ids"],
                ) + end
                generated = suffix if conditioned_prefix else start + suffix
                if len(generated) > self.config.action_token_max_length:
                    raise ValueError("Action token target exceeds action_token_max_length; targets cannot be truncated")
                extension = prefix.new_tensor(start + suffix)
                prefix = torch.cat((prefix, extension))
                language = torch.cat((language, torch.full_like(extension, -100)))
                prefix_targets = [-100] * len(start) if conditioned_prefix else start
                targets = torch.cat((targets, extension.new_tensor(prefix_targets + suffix)))
                token_type = torch.cat((token_type, extension.new_tensor(
                    ([0] * len(start) if conditioned_prefix else [1] * len(start)) + [1] * len(suffix),
                )))
            sequences.append(prefix)
            language_targets.append(language)
            action_targets.append(targets)
            token_types.append(token_type)
        pad = int(text_tokenizer.pad_token_id or 0)
        lengths = input_ids.new_tensor([len(row) for row in sequences])
        packed = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=pad)
        valid = torch.arange(packed.shape[1], device=packed.device)[None] < lengths[:, None]
        return (
            packed, valid.long(),
            torch.nn.utils.rnn.pad_sequence(language_targets, batch_first=True, padding_value=-100),
            torch.nn.utils.rnn.pad_sequence(action_targets, batch_first=True, padding_value=-100),
            torch.nn.utils.rnn.pad_sequence(token_types, batch_first=True, padding_value=1),
        )

    def forward(
        self, input_ids, attention_mask, labels=None, action_input=None,
        pixel_values=None, image_grid_thw=None, video_grid_thw=None, pixel_values_videos=None,
        run_generator=True, compute_lm_loss=False, return_lm_logits=False,
        return_lm_statistics=False, return_loss=True, **kwargs,
    ):
        ids, mask, language, actions, token_types = self._training_sequences(
            input_ids, attention_mask, labels,
            action_input, run_action=run_generator,
        )
        inputs = self.understander_backend.generation_kwargs(
            input_ids=ids, attention_mask=mask, pixel_values=pixel_values,
            image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
            pixel_values_videos=pixel_values_videos,
        )
        native_model = self._unwrap_vlm_model()
        if "token_type_ids" in inspect.signature(native_model.forward).parameters:
            # Prefix-LM backends need explicit target positions even during eval;
            # otherwise a teacher-forced suffix can see future action tokens.
            inputs["token_type_ids"] = token_types
            inputs["labels"] = torch.where(actions != -100, actions, language)
        with self.understander_runtime.native_visual_memory(
            **inputs, **{key: value for key, value in kwargs.items() if key.startswith("visual_memory_")},
        ):
            output = self.understander(**inputs, use_cache=False, return_dict=True)
        if not return_loss:
            return {"logits": output.logits}
        logits = output.logits[:, :-1].float()
        action_labels = actions[:, 1:]
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), action_labels.reshape(-1),
            ignore_index=-100, reduction="none",
        ).reshape_as(action_labels)
        counts = (action_labels != -100).sum(dim=1)
        per_sample = losses.sum(dim=1) / counts.clamp_min(1)
        loss_action = per_sample.sum() / (counts > 0).sum().clamp_min(1)
        result = {"loss": loss_action, "loss_action": loss_action,
                  "action_valid_token_count": counts.sum()}
        if compute_lm_loss:
            lm_labels = language[:, 1:]
            lm_sum = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), lm_labels.reshape(-1),
                ignore_index=-100, reduction="sum",
            )
            lm_count = (lm_labels != -100).sum()
            loss_lm = lm_sum / lm_count.clamp_min(1)
            result.update(loss=loss_action + loss_lm, loss_lm=loss_lm,
                          loss_lm_sum=lm_sum, lm_valid_token_count=lm_count)
            if return_lm_statistics:
                result.update(lm_statistics(logits, lm_labels))
            if return_lm_logits:
                result.update(lm_logits=logits, lm_labels=lm_labels)
        return result

    def get_action(self, *args, **kwargs):
        from enactive.modeling.models.understander.runtime import generate_understander_actions

        return generate_understander_actions(self, *args, **kwargs)

    def build_training_feature_adapter(self, **kwargs):
        from enactive.modeling.models.understander.runtime import build_understander_training_feature_adapter

        return build_understander_training_feature_adapter(self, **kwargs)

    @classmethod
    def prepare_init_export_contract(cls, model_args, data_args, **kwargs):
        from enactive.modeling.models.understander.init_export import prepare_init_export_contract

        return prepare_init_export_contract(model_args, data_args, **kwargs)

    @classmethod
    def export_init_checkpoint(cls, **kwargs):
        from enactive.modeling.models.understander.init_export import export_understander_init

        return export_understander_init(**kwargs)
