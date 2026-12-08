# Conditioned-mode Enactive model.
from functools import partial
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BatchFeature
from enactive.core.common.rank_logging import rank0_print

# 假设已安装 enactive 包 (pip install -e .)
from enactive.modeling.models.conditioned.generator_model import ConditionedGenerator
from enactive.modeling.models.conditioned.assembly import (
    CONDITIONED_CONDITION_PROJECTOR_MLP,
    CONDITIONED_CONDITION_PROJECTOR_QFORMER,
    CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS,
    CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES,
    resolve_conditioned_assembly,
)
from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig
from enactive.modeling.models.common.enactive_base import EnactiveBase
from enactive.modeling.models.common.model_catalog import model_stream_capabilities
from enactive.modeling.models.common.rtc_training import attach_flow_training_seeds
from enactive.core.common.dtype import coerce_torch_dtype
from enactive.modeling.models.conditioned.config import (
    ConditionedConfig,
    conditioned_structure_overrides,
    require_conditioned_structure_match,
    resolve_conditioned_bridge_config,
)


class ConditionedModel(EnactiveBase):
    config_class = ConditionedConfig
    stream_capabilities = model_stream_capabilities("conditioned")
    uses_condition_bridge_training = True
    supports_action_horizon_retarget = True

    def resolve_action_dim(self) -> int:
        return int(self.config.dit_config["generator_cfg"]["action_dim"])

    def validate_training_action_dim(self, requested: int) -> None:
        from enactive.modeling.models.common.flow_action_config import validate_flow_action_dim

        validate_flow_action_dim(self.config, self.generator.config, self.generator.flow_model.config, requested)

    def _update_generator_config(self, values) -> None:
        from enactive.modeling.models.common.flow_action_config import update_flow_action_config

        update_flow_action_config(self.config, self.generator.config, self.generator.flow_model.config, values)

    def configure_action_training(self, overrides, *, key_action_horizon=None, nondefault_options=None) -> None:
        self._update_generator_config(overrides)
        self.config.dit_config["fast_tokenizer_type"] = self.config.fast_tokenizer_type
        if key_action_horizon is not None:
            self.config.dit_config["key_action_horizon"] = int(key_action_horizon)

    def configure_bridge(self, *, two_stream: bool | None, per_token_output_proj: bool | None) -> None:
        actual = (bool(self.bridge.use_per_token_output_proj)
                  if self.conditioned_assembly.condition_projector == CONDITIONED_CONDITION_PROJECTOR_QFORMER else True)
        if per_token_output_proj is not None and actual != bool(per_token_output_proj):
            raise ValueError(
                "bridge_use_per_token_output_proj is checkpoint-owned and cannot be changed at runtime; "
                f"checkpoint={actual}, requested={bool(per_token_output_proj)}"
            )
        if two_stream is not None:
            self.config.bridge_use_two_stream = bool(two_stream)
        self.bridge_use_two_stream = bool(self.config.bridge_use_two_stream)
        self.config.bridge_use_per_token_output_proj = actual

    def apply_training_overrides(self, model_args) -> None:
        super().apply_training_overrides(model_args)
        self.configure_bridge(
            two_stream=model_args.bridge_use_two_stream,
            per_token_output_proj=model_args.bridge_use_per_token_output_proj,
        )

    def _configure_action_modules(self, policy) -> None:
        self.bridge.requires_grad_(bool(policy.tune_bridge))
        self.generator.flow_model.set_trainable_parameters(
            tune_projector=bool(policy.tune_generator), tune_diffusion_model=bool(policy.tune_generator),
        )

    def set_action_normalization(self, stats) -> None:
        self.generator.flow_model.set_flow_matching_norm_stats(stats)

    def action_normalization_bounds(self):
        return self.generator.flow_model.action_normalization_bounds()

    @classmethod
    def prepare_training_load_config(
        cls,
        path: str,
        model_args,
        *,
        action_horizon: int | None = None,
    ) -> ConditionedConfig:
        config = cls.config_class.from_pretrained(path)
        for field in ("dit_config", "bridge_config"):
            require_conditioned_structure_match(
                getattr(config, field),
                conditioned_structure_overrides(getattr(model_args, field, None), field=field),
                path=field,
            )
        requested_tokens = getattr(model_args, "num_latent_tokens", None)
        if requested_tokens is not None:
            require_conditioned_structure_match(
                {"num_latent_tokens": config.num_latent_tokens},
                {"num_latent_tokens": int(requested_tokens)}, path="",
            )
        requested_rtc_delay = int(
            getattr(model_args, "rtc_training_max_delay_steps", 0) or 0
        )
        assembly = config.conditioned_assembly
        if requested_rtc_delay > 0 and not assembly.supports_action_prefix_conditioning:
            raise ValueError(
                "Conditioned action-prefix training requires an action core that provides "
                "action_prefix_conditioning"
            )
        if (
            assembly.has_fixed_action_horizon
            and action_horizon is not None
            and int(action_horizon) != int(config.action_horizon)
        ):
            raise ValueError(
                "joint_attention_dit Horizon is fixed by its learned action positional "
                f"embedding: checkpoint={config.action_horizon}, data={action_horizon}"
            )
        return cls.apply_training_action_horizon_contract(
            config,
            action_horizon=action_horizon,
        )

    @classmethod
    def export_init_checkpoint(cls, **kwargs) -> str:
        from enactive.modeling.models.conditioned.init_export import export_conditioned_init
        from enactive.modeling.models.conditioned.generator_checkpoint import (
            ensure_conditioned_generator_checkpoint,
        )

        assembly = resolve_conditioned_assembly(
            action_core=kwargs.pop("conditioned_action_core", None),
            condition_source=kwargs.pop("conditioned_condition_source", None),
            condition_projector=kwargs.pop("conditioned_condition_projector", None),
        )
        generator_path = kwargs.pop("generator_path", None)
        generator_output_dir = kwargs.pop("generator_output_dir", None)
        gr00t_checkpoint = kwargs.pop("gr00t_checkpoint", None)
        depth_anything_checkpoint = kwargs.pop("depth_anything_checkpoint", None)
        dinov2_encoder_name = kwargs.pop("dinov2_encoder_name", "vits")
        force_export = bool(kwargs.pop("force_export_init", False))
        has_component_sources = bool(gr00t_checkpoint or depth_anything_checkpoint)
        has_component_output = bool(generator_output_dir and (Path(generator_output_dir) / "config.json").is_file())
        if not generator_path and (has_component_sources or has_component_output):
            if not assembly.consumes_generator_images:
                raise ValueError("GR00T/DepthAnything generator sources require the image-consuming action core")
            generator_path = generator_output_dir or str(Path(kwargs["output_dir"]).with_name(Path(kwargs["output_dir"]).name + "-generator"))
            ensure_conditioned_generator_checkpoint(
                model_name_or_path=generator_path,
                gr00t_checkpoint=gr00t_checkpoint,
                depth_anything_checkpoint=depth_anything_checkpoint,
                dinov2_encoder_name=dinov2_encoder_name,
                force_export_init=force_export,
                device=kwargs.get("device"),
            )
        if not generator_path and assembly.consumes_generator_images:
            structure = conditioned_structure_overrides(kwargs.get("dit_config"), field="dit_config")
            structure.setdefault("dinov2_encoder_name", dinov2_encoder_name)
            kwargs["dit_config"] = structure
        return export_conditioned_init(
            generator_path=generator_path,
            **assembly.to_config_dict(),
            **kwargs,
        )

    @classmethod
    def prepare_init_export_contract(
        cls,
        model_args,
        data_args,
        *,
        action_dim: int,
        action_horizon: int,
        torch_dtype: torch.dtype,
        runtime_args=None,
    ) -> tuple[dict, dict]:
        vlm_path = getattr(model_args, "vlm_path", None)
        if vlm_path is None or not str(vlm_path).strip():
            raise ValueError("vlm_path is required to auto-export a conditioned init checkpoint")
        assembly = resolve_conditioned_assembly(
            action_core=getattr(model_args, "conditioned_action_core", None),
            condition_source=getattr(model_args, "conditioned_condition_source", None),
            condition_projector=getattr(model_args, "conditioned_condition_projector", None),
        )
        understander_dtype = torch_dtype
        generator_dtype = torch_dtype
        if runtime_args is not None:
            from enactive.core.config.precision import normalize_parameter_precision_overrides

            overrides = normalize_parameter_precision_overrides(
                getattr(runtime_args, "parameter_precision_overrides", None)
            )
            dtype_by_name = {
                "fp32": torch.float32,
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
            }
            if "understander" in overrides:
                understander_dtype = dtype_by_name[overrides["understander"]]
            if "generator" in overrides:
                generator_dtype = dtype_by_name[overrides["generator"]]
        structures = {
            field: conditioned_structure_overrides(getattr(model_args, field, None), field=field)
            for field in ("dit_config", "bridge_config")
        }
        num_latent_tokens = getattr(model_args, "num_latent_tokens", None)
        expected_structure = {}

        def add_expected(path, value):
            if isinstance(value, dict):
                for key, child in value.items():
                    add_expected(f"{path}.{key}", child)
            else:
                expected_structure[path] = value

        for field, structure in structures.items():
            add_expected(field, structure)
        if num_latent_tokens is not None:
            expected_structure["num_latent_tokens"] = int(num_latent_tokens)
        return {
            "vlm_path": vlm_path,
            "generator_path": model_args.conditioned_generator_path,
            **structures,
            "num_latent_tokens": num_latent_tokens,
            "state_input_mode": getattr(model_args, "state_input_mode", "gen"),
            **assembly.to_config_dict(),
            "generator_output_dir": model_args.conditioned_generator_output_dir,
            "gr00t_checkpoint": model_args.gr00t_checkpoint,
            "depth_anything_checkpoint": model_args.depth_anything_checkpoint,
            "dinov2_encoder_name": model_args.dinov2_encoder_name,
            "conditioned_condition_layer_index": int(
                -1
                if getattr(model_args, "conditioned_condition_layer_index", None) is None
                else model_args.conditioned_condition_layer_index
            ),
            "conditioned_condition_visual_layer_index": getattr(
                model_args,
                "conditioned_condition_visual_layer_index",
                None,
            ),
            "prompt_path": data_args.prompt_path,
            "understander_backend": model_args.understander_backend or "auto",
            "action_horizon": int(action_horizon),
            "action_dim": int(action_dim),
            "rtc_training_max_delay_steps": int(getattr(model_args, "rtc_training_max_delay_steps", 0) or 0),
            "torch_dtype": torch_dtype,
            "understander_torch_dtype": understander_dtype,
            "generator_torch_dtype": generator_dtype,
            "force_export_init": bool(model_args.force_export_init),
            "verify": False,
        }, {
            "expected_config_values": {
                **expected_structure,
                "action_horizon": int(action_horizon),
                "dit_config.generator_cfg.action_horizon": int(action_horizon),
                "conditioned_condition_layer_index": int(
                    -1
                    if getattr(model_args, "conditioned_condition_layer_index", None) is None
                    else model_args.conditioned_condition_layer_index
                ),
                "conditioned_condition_visual_layer_index": getattr(
                    model_args,
                    "conditioned_condition_visual_layer_index",
                    None,
                ),
                **assembly.to_config_dict(),
            },
        }

    def validate_training_action_horizon(self, action_horizon: int) -> None:
        expected = int(action_horizon)
        values = {
            "config": getattr(self.config, "action_horizon", None),
            "config.generator": self.config.dit_config.get("generator_cfg", {}).get("action_horizon"),
            "generator": getattr(self.generator.flow_model, "action_horizon", None),
            "generator.config": getattr(
                self.generator.flow_model.config,
                "action_horizon",
                None,
            ),
        }
        mismatches = {key: value for key, value in values.items() if value is None or int(value) != expected}
        if mismatches:
            raise ValueError(
                f"ConditionedModel Horizon retarget did not reach every generator owner: "
                f"expected={expected}, mismatches={mismatches}"
            )

    def _resolve_bridge_use_two_stream(self) -> bool:
        cfg_value = getattr(self.config, "bridge_use_two_stream", None)
        if cfg_value is not None:
            return bool(cfg_value)
        return False

    def refresh_understander_binding(self, refresh_generator: bool = False) -> None:
        del refresh_generator
        self._init_understander_runtime(
            visual_memory=getattr(self.config, "visual_memory", None),
            geometry_memory=getattr(self.config, "geometry_memory", None),
        )

    def _after_understander_lora_configured(self) -> None:
        # Latent trajectory tokens are newly added rows and must remain trainable
        # when the rest of the base VLM is frozen behind LoRA adapters.
        if self.conditioned_assembly.requires_latent_tokens:
            self.understander.get_input_embeddings().requires_grad_(True)

    def __init__(self, config: ConditionedConfig):
        super().__init__(config)
        self.config = config

        # 解析目标 dtype，确保它是 torch.dtype 对象
        target_dtype = coerce_torch_dtype(config.dtype, default=torch.float32)

        rank0_print(f"[ConditionedModel] Model initializing with target dtype: {target_dtype}")

        # ==========================================================
        # 1. VLM — shared init from EnactiveBase
        # ==========================================================
        self._init_understander(config)
        self._init_understander_runtime(
            visual_memory=getattr(config, "visual_memory", None),
            geometry_memory=getattr(config, "geometry_memory", None),
        )

        self.conditioned_assembly = config.conditioned_assembly
        dit_cfg_obj = ConditionedGeneratorConfig(
            action_core=self.conditioned_assembly.action_core,
            **config.dit_config,
        )
        self.uses_condition_bridge_training = self.conditioned_assembly.uses_condition_bridge
        self.training_consumes_generator_images = self.conditioned_assembly.consumes_generator_images

        # ==========================================================
        # 2. Condition source and projector
        # ==========================================================
        vlm_hidden_dim = int(self.understander_backend.hidden_size_from_config(self.understander.config))
        config.bridge_config = resolve_conditioned_bridge_config(vlm_hidden_dim, config.bridge_config)
        self.vlm_layer_index = int(config.conditioned_condition_layer_index)
        target_dim = int(dit_cfg_obj.generator_cfg.und_embedding_dim)
        rank0_print(
            f"[Enactive] Conditioned condition: source={self.conditioned_assembly.condition_source}, "
            f"projector={self.conditioned_assembly.condition_projector}, "
            f"VLM({vlm_hidden_dim}) -> generator({target_dim})"
        )

        self.num_latent_tokens = config.num_latent_tokens
        if self.conditioned_assembly.requires_latent_tokens:
            tokenizer = self.understander_processor.tokenizer
            new_tokens = [f"<|traj_{i}|>" for i in range(self.num_latent_tokens)]
            tokens_added = 0
            if new_tokens[0] not in tokenizer.get_vocab():
                rank0_print(f"[Enactive] Adding {len(new_tokens)} special latent tokens to tokenizer...")
                tokens_added = tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
            current_embedding_size = self.understander.get_input_embeddings().weight.shape[0]
            tokenizer_vocab_size = len(tokenizer)
            if current_embedding_size != tokenizer_vocab_size:
                self.understander.resize_token_embeddings(tokenizer_vocab_size)
            self.latent_token_ids = tokenizer.convert_tokens_to_ids(new_tokens)
            if tokens_added > 0:
                input_embeddings = self.understander.get_input_embeddings()
                with torch.no_grad():
                    for token_id in self.latent_token_ids:
                        input_embeddings.weight[token_id] = torch.normal(
                            mean=0.0,
                            std=0.02,
                            size=(input_embeddings.weight.shape[1],),
                            device=input_embeddings.weight.device,
                            dtype=input_embeddings.weight.dtype,
                        )
            self.register_buffer(
                "latent_token_ids_tensor",
                torch.tensor(self.latent_token_ids, dtype=torch.long),
                persistent=False,
            )
            if hasattr(config, "peft_config") and config.peft_config:
                self.understander.get_input_embeddings().requires_grad_(True)

        condition_projector = self.conditioned_assembly.condition_projector
        self.bridge_use_two_stream = self._resolve_bridge_use_two_stream()
        if condition_projector == CONDITIONED_CONDITION_PROJECTOR_QFORMER:
            from enactive.modeling.models.conditioned.q_former import QFormerProjector

            stream_mode = "two-stream" if self.bridge_use_two_stream else "single-stream"
            rank0_print(
                f"[Enactive] Bridge Setup: Initializing Q-Former Bridge "
                f"(queries={config.num_latent_tokens}, layers={config.bridge_config['q_former_num_layers']}, {stream_mode})"
            )
            self.bridge = QFormerProjector(
                d_model=vlm_hidden_dim,
                num_queries=config.num_latent_tokens,
                num_heads=config.bridge_config["q_former_num_heads"],
                num_layers=config.bridge_config["q_former_num_layers"],
                dropout=config.bridge_config["q_former_dropout"],
                input_dim=vlm_hidden_dim,
                output_dim=target_dim,
                use_per_token_output_proj=getattr(config, "bridge_use_per_token_output_proj", True),
            )
        elif condition_projector == CONDITIONED_CONDITION_PROJECTOR_MLP:
            rank0_print("[Enactive] Bridge Setup: Initializing MLP Bridge for feature alignment.")
            self.bridge = nn.Sequential(
                nn.LayerNorm(vlm_hidden_dim, eps=1e-6),
                nn.Linear(vlm_hidden_dim, target_dim),
                nn.GELU(),
                nn.Linear(target_dim, target_dim),
                nn.Dropout(p=0.1),
            )
        else:
            if vlm_hidden_dim != target_dim:
                raise ValueError(
                    "conditioned_condition_projector='identity' requires matching source and action-core "
                    f"condition dimensions, got {vlm_hidden_dim} and {target_dim}"
                )
            self.bridge = nn.Identity()
        self.condition_projector_type = condition_projector
        self.bridge.to(dtype=target_dtype)

        # ==========================================================
        # 3. Generator: DiT generator
        # ==========================================================
        self.generator = ConditionedGenerator(dit_cfg_obj)
        generator_dtype = coerce_torch_dtype(
            dit_cfg_obj.generator_cfg.model_dtype,
            default=target_dtype,
        )
        self.generator.to(dtype=generator_dtype)

    def _append_condition_source_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        if not self.conditioned_assembly.requires_latent_tokens:
            return input_ids, attention_mask
        latent_ids = self.latent_token_ids_tensor.to(input_ids.device).expand(input_ids.shape[0], -1)
        latent_mask = torch.ones(
            input_ids.shape[0],
            self.num_latent_tokens,
            device=input_ids.device,
            dtype=attention_mask.dtype,
        )
        return (
            torch.cat((input_ids, latent_ids), dim=1),
            torch.cat((attention_mask, latent_mask), dim=1),
        )

    def _select_condition_source(
        self,
        *,
        vlm_out,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        hidden_state = vlm_out.hidden_states[self.vlm_layer_index]
        if self.conditioned_assembly.condition_source == CONDITIONED_CONDITION_SOURCE_LATENT_TOKENS:
            tokens = hidden_state[:, -self.num_latent_tokens :, :]
            mask = attention_mask[:, -self.num_latent_tokens :]
            return tokens, mask, None

        visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for token_id in self._visual_token_ids():
            visual_mask |= input_ids == token_id
        visual_mask &= attention_mask.bool()
        visual_layer_index = getattr(
            self.config,
            "conditioned_condition_visual_layer_index",
            None,
        )
        if visual_layer_index is not None and visual_mask.any():
            hidden_visual = vlm_out.hidden_states[visual_layer_index].detach()
            hidden_state = torch.where(
                visual_mask.unsqueeze(-1).expand_as(hidden_state),
                hidden_visual,
                hidden_state,
            )
        return hidden_state, attention_mask, visual_mask

    def _project_condition_source(
        self,
        *,
        source_tokens: torch.Tensor,
        source_mask: torch.Tensor,
        visual_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        projector_parameter = next(self.bridge.parameters(), None)
        projector_tokens = (
            source_tokens.to(dtype=projector_parameter.dtype)
            if projector_parameter is not None
            else source_tokens
        )
        if self.condition_projector_type == CONDITIONED_CONDITION_PROJECTOR_QFORMER:
            condition_tokens = self.bridge(
                projector_tokens,
                key_padding_mask=source_mask == 0,
                visual_mask=(
                    visual_mask
                    if self.bridge_use_two_stream and visual_mask is not None
                    else None
                ),
            )
            condition_mask = torch.ones(
                condition_tokens.shape[:2],
                device=source_mask.device,
                dtype=source_mask.dtype,
            )
            return condition_tokens, condition_mask
        return self.bridge(projector_tokens), source_mask

    def _condition_from_vlm_output(
        self,
        *,
        vlm_out,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        source_tokens, source_mask, visual_mask = self._select_condition_source(
            vlm_out=vlm_out,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        return self._project_condition_source(
            source_tokens=source_tokens,
            source_mask=source_mask,
            visual_mask=visual_mask,
        )

    @staticmethod
    def _compute_token_diversity_loss(nav_embeddings: torch.Tensor) -> torch.Tensor:
        """Penalize high pairwise cosine similarity between bridge output tokens.

        Encourages the N bridge tokens to encode distinct information, preventing
        the token collapse observed during long training (intra_token_cos rising
        from ~0.13 to 0.51).

        Args:
            nav_embeddings: (B, N, D) bridge output tokens.

        Returns:
            Scalar loss: mean squared off-diagonal cosine similarity.
        """
        N = nav_embeddings.shape[1]
        if N <= 1:
            return nav_embeddings.new_zeros(())
        z = F.normalize(nav_embeddings.float(), dim=-1)  # (B, N, D)
        gram = torch.bmm(z, z.transpose(1, 2))  # (B, N, N)
        eye = torch.eye(N, device=gram.device, dtype=gram.dtype).unsqueeze(0)
        off_diag = gram * (1.0 - eye)  # zero diagonal
        num_pairs = N * (N - 1)
        return (off_diag**2).sum(dim=(1, 2)).mean() / num_pairs

    @staticmethod
    def _compute_branch_consistency_loss(
        student_nav_embeddings: torch.Tensor,
        teacher_nav_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Align prompt-only action-side bridge outputs to a full-context teacher.

        The teacher branch is expected to be detached / stop-grad before entering
        this loss so the consistency term only shapes the student (action-side)
        representation.
        """
        if student_nav_embeddings.shape != teacher_nav_embeddings.shape:
            raise ValueError(
                "Branch consistency requires matching nav embedding shapes, got "
                f"{tuple(student_nav_embeddings.shape)} vs {tuple(teacher_nav_embeddings.shape)}."
            )
        student = F.normalize(student_nav_embeddings.float(), dim=-1)
        teacher = F.normalize(teacher_nav_embeddings.float(), dim=-1)
        cosine = (student * teacher).sum(dim=-1)
        return (1.0 - cosine).mean()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor = None,
        prompt_input_ids: torch.Tensor = None,
        prompt_attention_mask: torch.Tensor = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        generator_images: torch.Tensor = None,
        action_input: BatchFeature = None,
        run_generator: bool = True,
        und_ar_mask: Optional[torch.Tensor] = None,
        generator_prompt_only: bool = False,
        infer_generate: bool = False,
        compute_lm_loss: bool = True,
        return_lm_statistics: bool = False,
        bridge_diversity_loss_weight: float = 0.0,
        bridge_branch_consistency_loss_weight: float = 0.0,
        flow_rtc_prefix_seeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        VLA 任务的前向传播
        """
        flow_noise = kwargs.pop("flow_noise", None)
        flow_sigmas = kwargs.pop("flow_sigmas", None)
        del und_ar_mask, infer_generate
        compute_lm_loss = bool(compute_lm_loss)
        bridge_diversity_loss_weight = float(bridge_diversity_loss_weight)
        bridge_branch_consistency_loss_weight = float(bridge_branch_consistency_loss_weight)
        batch_size = input_ids.shape[0]
        device = input_ids.device

        conditioned_branch_training = bool(generator_prompt_only)

        if conditioned_branch_training and prompt_input_ids is not None:
            loss_labels = labels if compute_lm_loss else None
            loss_lm = None
            lm_outputs = {}
            lm_hidden_states = None
            branch_consistency_weight = bridge_branch_consistency_loss_weight
            need_branch_consistency = bool(
                self.training
                and self.condition_projector_type == CONDITIONED_CONDITION_PROJECTOR_QFORMER
                and self.conditioned_assembly.condition_source
                == CONDITIONED_CONDITION_SOURCE_UNDERSTANDER_HIDDEN_STATES
                and branch_consistency_weight > 0.0
            )
            need_lm_forward = bool((loss_labels is not None) or need_branch_consistency)

            action_context_ids = prompt_input_ids
            action_context_mask = prompt_attention_mask
            if action_context_mask is None:
                action_context_mask = torch.ones_like(action_context_ids, dtype=attention_mask.dtype)

            final_input_ids, final_attention_mask = self._append_condition_source_tokens(
                action_context_ids,
                action_context_mask,
            )
            final_labels = None

            # Optimization: when both calls share the same pixel_values, run ViT only once.
            # We cache the visual encoder's output after the LM call and replay it
            # in the latent call. The cached tensor retains grad_fn so gradients from both
            # losses still accumulate in ViT params — mathematically identical to two runs.
            has_vision = (pixel_values is not None) or (pixel_values_videos is not None)
            _visual_module = self._get_understander_visual_module()
            _original_visual_fwd = _visual_module.forward if _visual_module is not None else None
            _visual_cache = {}

            if has_vision and need_lm_forward and _visual_module is not None:

                def _cache_fwd(*args, **kwargs):
                    out = _original_visual_fwd(*args, **kwargs)
                    _visual_cache["out"] = out
                    return out

                _visual_module.forward = _cache_fwd

            if need_lm_forward:
                try:
                    vlm_lm_out = self.understander(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=loss_labels,
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                        video_grid_thw=video_grid_thw,
                        pixel_values_videos=pixel_values_videos,
                        output_hidden_states=need_branch_consistency,
                        return_dict=True,
                        **kwargs,
                    )
                finally:
                    if _visual_module is not None:
                        _visual_module.forward = _original_visual_fwd
                loss_lm = vlm_lm_out.loss if loss_labels is not None else None
                lm_outputs = self._causal_lm_outputs_from_mean(
                    loss_lm=loss_lm, labels=loss_labels,
                    logits=vlm_lm_out.logits if return_lm_statistics else None,
                    return_lm_statistics=return_lm_statistics,
                )
                loss_lm = lm_outputs.get("loss_lm")
                if need_branch_consistency:
                    lm_hidden_states = vlm_lm_out.hidden_states

            if has_vision and _visual_cache and _visual_module is not None:

                def _replay_fwd(*args, **kwargs):
                    return _visual_cache["out"]

                _visual_module.forward = _replay_fwd

            # Both sources use the same full condition forward. A detached
            # prefix cache changed gradients depending on native cache support,
            # and did not match the single-branch/inference condition contract.
            try:
                vlm_out = self.understander(
                    input_ids=final_input_ids,
                    attention_mask=final_attention_mask,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    pixel_values_videos=pixel_values_videos,
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                    **kwargs,
                )
            finally:
                if _visual_module is not None:
                    _visual_module.forward = _original_visual_fwd

            if not run_generator:
                return {
                    "loss": loss_lm,
                    "loss_action": torch.tensor(0.0, device=input_ids.device),
                    **lm_outputs,
                }

            nav_embeddings, condition_mask = self._condition_from_vlm_output(
                vlm_out=vlm_out,
                input_ids=final_input_ids,
                attention_mask=final_attention_mask,
            )

            loss_bridge_diversity = None
            if self.training and self.condition_projector_type == CONDITIONED_CONDITION_PROJECTOR_QFORMER:
                bridge_diversity_weight = bridge_diversity_loss_weight
                if bridge_diversity_weight > 0.0:
                    loss_bridge_diversity = (
                        self._compute_token_diversity_loss(nav_embeddings).to(nav_embeddings.dtype)
                        * bridge_diversity_weight
                    )

            loss_branch_consistency = None
            if need_branch_consistency and lm_hidden_states is not None:
                bridge_was_training = bool(self.bridge.training)
                if bridge_was_training:
                    self.bridge.eval()
                try:
                    with torch.no_grad():
                        teacher_nav_embeddings, _ = self._condition_from_vlm_output(
                            vlm_out=SimpleNamespace(hidden_states=lm_hidden_states),
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                        )
                finally:
                    if bridge_was_training:
                        self.bridge.train()
                loss_branch_consistency = (
                    self._compute_branch_consistency_loss(
                        student_nav_embeddings=nav_embeddings,
                        teacher_nav_embeddings=teacher_nav_embeddings,
                    ).to(nav_embeddings.dtype)
                    * branch_consistency_weight
                )

            condition = BatchFeature(
                {
                    "nav_embeddings": nav_embeddings,
                    "attention_mask": condition_mask,
                }
            )
            outputs = self.generator(
                condition=condition,
                images=generator_images,
                action_input=action_input,
                noise=flow_noise,
                sigmas=flow_sigmas,
                rtc_prefix_seeds=flow_rtc_prefix_seeds,
            )
            outputs["loss_action"] = outputs["loss"]
            if loss_lm is not None:
                outputs.update(lm_outputs)
                outputs["loss"] = outputs["loss_action"] + loss_lm
            if loss_bridge_diversity is not None:
                outputs["loss_bridge_diversity"] = loss_bridge_diversity
                outputs["loss"] = outputs["loss"] + loss_bridge_diversity
            if loss_branch_consistency is not None:
                outputs["loss_branch_consistency"] = loss_branch_consistency
                outputs["loss"] = outputs["loss"] + loss_branch_consistency
            return outputs

        final_input_ids, final_attention_mask = self._append_condition_source_tokens(
            input_ids,
            attention_mask,
        )

        # 3.5 拼接 Labels (如果需要计算 VLM loss)
        loss_labels = labels if compute_lm_loss else None
        final_labels = None

        if loss_labels is not None:
            added_tokens = final_input_ids.shape[1] - input_ids.shape[1]
            if added_tokens:
                pad_labels = torch.full(
                    (batch_size, added_tokens),
                    -100,
                    device=device,
                    dtype=loss_labels.dtype,
                )
                final_labels = torch.cat([loss_labels, pad_labels], dim=1)
            else:
                final_labels = loss_labels

            # [Debug] 检查有效label的比例（用于诊断训练问题）
            if hasattr(self, "training") and self.training:
                valid_labels = (final_labels != -100).sum()
                if valid_labels == 0:
                    print("[Warning forward] All labels are -100; loss will be 0 and VLM will not train.")
                    print("  - Check dataset label preparation")
                    print(f"  - Original labels shape: {labels.shape}, valid tokens: {(labels != -100).sum()}")

        # 4. Run VLM (传入 input_ids，让模型自动触发视觉融合)
        vlm_out = self.understander(
            input_ids=final_input_ids,
            attention_mask=final_attention_mask,
            labels=final_labels,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            pixel_values_videos=pixel_values_videos,
            output_hidden_states=True,
            return_dict=True,
            **kwargs,
        )

        loss_lm = vlm_out.loss if final_labels is not None else None
        lm_outputs = self._causal_lm_outputs_from_mean(
            loss_lm=loss_lm, labels=final_labels,
            logits=vlm_out.logits if return_lm_statistics else None,
            return_lm_statistics=return_lm_statistics,
        )
        loss_lm = lm_outputs.get("loss_lm")

        if not run_generator:
            return {
                "loss": loss_lm,
                "loss_action": torch.tensor(0.0, device=input_ids.device),
                **lm_outputs,
            }

        nav_embeddings, condition_mask = self._condition_from_vlm_output(
            vlm_out=vlm_out,
            input_ids=final_input_ids,
            attention_mask=final_attention_mask,
        )

        # 6.4 Token Diversity Loss (prevent bridge token collapse during training)
        loss_bridge_diversity = None
        if self.training and self.condition_projector_type == CONDITIONED_CONDITION_PROJECTOR_QFORMER:
            bridge_diversity_weight = bridge_diversity_loss_weight
            if bridge_diversity_weight > 0.0:
                loss_bridge_diversity = (
                    self._compute_token_diversity_loss(nav_embeddings).to(nav_embeddings.dtype)
                    * bridge_diversity_weight
                )

        # 7. Run DiT
        # 构造 condition
        condition_data = {
            "nav_embeddings": nav_embeddings,
            "attention_mask": condition_mask,
        }
        condition = BatchFeature(condition_data)

        outputs = self.generator(
            condition=condition,
            images=generator_images,
            action_input=action_input,
            noise=flow_noise,
            sigmas=flow_sigmas,
            rtc_prefix_seeds=flow_rtc_prefix_seeds,
        )

        # 整合 Loss
        outputs["loss_action"] = outputs["loss"]
        if loss_lm is not None:
            outputs.update(lm_outputs)
            # 默认简单相加，Trainer 中可以覆盖
            outputs["loss"] = outputs["loss_action"] + loss_lm
        if loss_bridge_diversity is not None:
            outputs["loss_bridge_diversity"] = loss_bridge_diversity
            outputs["loss"] = outputs["loss"] + loss_bridge_diversity

        return outputs

    def build_training_batch_adapter(self, **_kwargs):
        flow_model = getattr(getattr(self, "generator", None), "flow_model", None)
        rtc_max_delay = int(
            getattr(
                getattr(flow_model, "config", None),
                "rtc_training_max_delay_steps",
                0,
            )
            or 0
        )
        if rtc_max_delay <= 0:
            return None

        return partial(attach_flow_training_seeds, domains=("flow_rtc_prefix",))

    def count_lm_valid_tokens(self, batch: dict) -> torch.Tensor:
        """Match the causal-LM backend's internal one-token label shift."""
        labels = batch.get("labels")
        if labels is None:
            input_ids = batch.get("input_ids")
            if input_ids is None:
                raise KeyError("Conditioned LM token counting requires labels or input_ids")
            return torch.zeros((), device=input_ids.device, dtype=torch.long)
        return (labels[:, 1:] != -100).sum()

    @torch.no_grad()
    def build_understander_condition(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_input_ids: Optional[torch.Tensor] = None,
        prompt_attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        generator_prompt_only: bool = False,
        infer_generate: bool = False,
        past_actions: Optional[torch.Tensor] = None,
        history_action_bounds=None,
        **kwargs,
    ):
        """
        [Async API] Understander forward pass: VLM -> generator condition
        逻辑：
        1) infer_generate: 是否先 generate 文本坐标。
        2) generator_prompt_only: DiT 动作上下文是否只使用 prompt。
        Returns dict with 'understander_condition', 'raw_text', 'valid'.
        """
        batch_size = input_ids.shape[0]
        device = input_ids.device
        tokenizer = self.understander_processor.tokenizer
        use_prompt_only_context = bool(generator_prompt_only)
        should_generate_coords = bool(infer_generate)
        # Shared condition calls also carry the action expert's inputs. They
        # are consumed during action generation, never by VLM text generation.
        for name in ("generator_images", "action_input", "generator_state", "understander_state", "num_inference_steps"):
            kwargs.pop(name, None)

        raw_text = ""
        matched_text = None
        context_input_ids = input_ids
        context_attention_mask = attention_mask
        action_context_input_ids = input_ids
        action_context_attention_mask = attention_mask

        # =================================================================
        # 1. [Step 1 & 2] Context Processing (Prompt + Optional Generation)
        # =================================================================
        if should_generate_coords:
            # 处理停止符
            terminators = (
                [tokenizer.eos_token_id]
                if isinstance(tokenizer.eos_token_id, int)
                else list(tokenizer.eos_token_id or [])
            )
            im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int):
                terminators.append(im_end)

            # 生成 (Greedy Search)
            gen_output = self.understander.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                pixel_values_videos=pixel_values_videos,
                max_new_tokens=128,  # 足够生成坐标即可
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=True,  # 必须：返回 dict 以获取 past_key_values
                output_scores=False,
                eos_token_id=terminators,
                pad_token_id=tokenizer.pad_token_id,
                **kwargs,
            )

            # 获取 Cache 和 生成内容
            generated_sequences = gen_output.sequences
            context_input_ids = generated_sequences

            # 生成分支的 attention_mask：基于 pad token 构造，避免把 pad 当作有效 token
            if tokenizer.pad_token_id is not None:
                context_attention_mask = (generated_sequences != tokenizer.pad_token_id).to(attention_mask.dtype)
            else:
                context_attention_mask = torch.ones_like(generated_sequences, dtype=attention_mask.dtype, device=device)

            # 解码文本 (用于 Debug 和 Regex 提取)
            # gen_output.sequences 包含 [Prompt, Generated]
            new_tokens = generated_sequences[:, input_ids.shape[1] :]
            raw_texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            raw_text = raw_texts[0]  # backward compat: single string

            # --- Regex 匹配 (per-item for batch support) ---
            loaded_pattern = self._load_prompt_config()
            default_pattern = r"(-?\d+\.?\d*)[,\s]+(-?\d+\.?\d*)[,\s]+(-?\d+\.?\d*)"
            pattern = loaded_pattern if loaded_pattern else default_pattern

            matched_texts = []
            for rt in raw_texts:
                m = re.search(pattern, rt, re.DOTALL | re.IGNORECASE)
                matched_texts.append(m.group(0) if m else None)
            matched_text = matched_texts[0]  # backward compat

            action_context_input_ids = context_input_ids
            action_context_attention_mask = context_attention_mask

        else:
            # --- 隐式模式：Latent Tokens 直接接在 Prompt 后面 ---
            context_input_ids = input_ids
            if attention_mask is None:
                context_attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
            else:
                context_attention_mask = attention_mask

            action_context_input_ids = context_input_ids
            action_context_attention_mask = context_attention_mask

        if use_prompt_only_context and prompt_input_ids is not None:
            action_context_input_ids = prompt_input_ids
            if prompt_attention_mask is not None:
                action_context_attention_mask = prompt_attention_mask
            else:
                action_context_attention_mask = torch.ones_like(
                    prompt_input_ids,
                    dtype=context_attention_mask.dtype,
                    device=prompt_input_ids.device,
                )
        elif use_prompt_only_context and prompt_input_ids is None:
            # prompt_input_ids 未提供时，用原始 input_ids（即生成前的 prompt）兜底，
            # 避免错误地使用 infer_generate 生成后的 full context 做 action conditioning，
            # 导致训练/推理分布不匹配。
            print(
                "[Enactive] Warning: generator_prompt_only=True but prompt_input_ids is None; fallback to original input_ids (pre-generation prompt)."
            )
            action_context_input_ids = input_ids
            action_context_attention_mask = (
                attention_mask
                if attention_mask is not None
                else torch.ones_like(input_ids, dtype=context_attention_mask.dtype, device=device)
            )

        if past_actions is not None:
            action_context_input_ids, action_context_attention_mask = self._inject_history_action_tokens(
                action_context_input_ids,
                action_context_attention_mask,
                past_actions,
                history_action_bounds=history_action_bounds,
            )

        full_input_ids, full_attention_mask = self._append_condition_source_tokens(
            action_context_input_ids,
            action_context_attention_mask,
        )

        # 2.3 Forward
        # [Fix] 对 [Context + Latent] 做一次完整 Forward，避免 mRoPE/cache 对齐问题
        vlm_out = self.understander(
            input_ids=full_input_ids,
            attention_mask=full_attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            pixel_values_videos=pixel_values_videos,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )

        nav_embeddings, condition_mask = self._condition_from_vlm_output(
            vlm_out=vlm_out,
            input_ids=full_input_ids,
            attention_mask=full_attention_mask,
        )

        return {
            "understander_condition": nav_embeddings,
            "und_pad_mask": condition_mask,
            "action_context_input_ids": action_context_input_ids,
            "action_context_attention_mask": action_context_attention_mask,
            "full_context_input_ids": full_input_ids,
            "full_context_attention_mask": full_attention_mask,
            "raw_text": raw_text,
            "raw_texts": raw_texts if should_generate_coords else [""] * batch_size,
            "matched_text": matched_text,
            "matched_texts": matched_texts if should_generate_coords else [None] * batch_size,
            "valid": True,
        }

    @torch.no_grad()
    def generate_policy_action(
        self,
        understander_condition: torch.Tensor,
        generator_images: torch.Tensor,
        action_input: BatchFeature,
        und_pad_mask: Optional[torch.Tensor] = None,
        num_inference_steps: int = None,
        action_dim: int | None = None,
        cfg_scale: float = None,
        generator_state=None,
        understander_state=None,
        inject_rel_pose_generator: Optional[bool] = None,
        state_min=None,
        state_max=None,
        normalizer=None,
        logger=None,
        **kwargs,
    ):
        """
        [Async API] Generator forward pass: understander condition -> action
        """
        # 确保 understander_condition 维度正确
        if understander_condition is None:
            raise ValueError("[Enactive] understander_condition is None. Check VLM generation.")

        # 构造 condition
        condition_data = {"nav_embeddings": understander_condition}
        if und_pad_mask is not None:
            condition_data["attention_mask"] = und_pad_mask
        condition = BatchFeature(condition_data)

        action_input = self._auto_prepare_action_input_for_policy(
            action_input=action_input,
            generator_state=generator_state,
            understander_state=understander_state,
            inject_rel_pose_generator=inject_rel_pose_generator,
            state_min=state_min,
            state_max=state_max,
            normalizer=normalizer,
            logger=logger,
        )

        # 确保 generator_images 维度正确 (B, T, C, H, W)
        if generator_images is not None and len(generator_images.shape) == 4:
            generator_images = generator_images.unsqueeze(1)  # Add time dim if missing

        # DiT 推理
        outputs = self.generator.get_action(
            condition=condition,
            images=generator_images,
            action_input=action_input,
            num_inference_steps=num_inference_steps,
            cfg_scale=cfg_scale,
            initial_noise=kwargs.get("initial_noise"),
            action_prefix=kwargs.get("action_prefix"),
            action_prefix_length=kwargs.get("action_prefix_length"),
        )

        # 裁剪有效维度。默认从 checkpoint config 解析，避免把非导航
        # embodiment 固定成历史 4D 导航动作。
        if action_dim is None:
            action_dim = self.resolve_action_dim()
        if action_dim is not None:
            action_pred_full = outputs["action_pred"]
            action_pred_valid = action_pred_full[:, :, :action_dim]
            outputs["action_pred"] = action_pred_valid
            outputs["action_pred_full"] = action_pred_full

        return outputs

    @property
    def supports_policy_action_prefix_conditioning(self) -> bool:
        return self.conditioned_assembly.supports_action_prefix_conditioning

    def configure_policy_input_runtime(
        self,
        *,
        checkpoint,
        manifest: dict,
        num_inference_steps: int,
    ) -> dict:
        metadata = super().configure_policy_input_runtime(
            checkpoint=checkpoint,
            manifest=manifest,
            num_inference_steps=num_inference_steps,
        )
        metadata.update(self.conditioned_assembly.to_config_dict())
        metadata.update(
            {
                "conditioned_condition_layer_index": int(
                    self.config.conditioned_condition_layer_index
                ),
                "conditioned_condition_visual_layer_index": (
                    self.config.conditioned_condition_visual_layer_index
                ),
            }
        )
        return metadata

    @property
    def action_prefix_training_max_delay_steps(self) -> int:
        if not self.supports_policy_action_prefix_conditioning:
            return 0
        flow_config = getattr(
            getattr(getattr(self, "generator", None), "flow_model", None),
            "config",
            None,
        )
        return int(getattr(flow_config, "rtc_training_max_delay_steps", 0) or 0)

    def encode_policy_action_prefix(
        self,
        actions,
        *,
        proprio_state=None,
        device: torch.device,
        normalizer=None,
    ) -> torch.Tensor:
        if not self.supports_policy_action_prefix_conditioning:
            raise ValueError(
                "The configured Conditioned action core does not provide action-prefix conditioning"
            )
        from enactive.modeling.models.common.policy_runtime import (
            encode_default_policy_action_prefix,
        )

        return encode_default_policy_action_prefix(
            self,
            actions,
            device=device,
            normalizer=normalizer,
            proprio_state=proprio_state,
        )
