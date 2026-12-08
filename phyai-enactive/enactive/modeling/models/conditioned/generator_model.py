from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from transformers import BatchFeature
from transformers import PreTrainedModel

from enactive.modeling.models.conditioned.assembly import (
    CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT,
    CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT,
)
from enactive.modeling.models.conditioned.generator_config import ConditionedGeneratorConfig
from enactive.modeling.models.conditioned.cross_attention_generator import CrossAttentionFlowMatchingGenerator
from enactive.modeling.models.conditioned.joint_attention_dit import (
    JointAttentionFlowMatchingGenerator,
)
from enactive.modeling.models.conditioned.encoder.vision import DinoV2Encoder, ImageGoalEncoder, grid_pooling
from enactive.modeling.models.conditioned.encoder.point import PointGoalEncoder
from enactive.modeling.models.conditioned.q_former import QFormerProjector


class _ConditionedActionCoreStrategy(ABC):
    """Internal action-core strategy for ConditionedGenerator."""

    def build_vision_components(self, config: ConditionedGeneratorConfig) -> tuple[torch.nn.Module | None, torch.nn.Module | None]:
        return None, None

    @abstractmethod
    def build_flow_model(self, config: ConditionedGeneratorConfig) -> torch.nn.Module:
        raise NotImplementedError

    def build_observation(
        self, generator: "ConditionedGenerator", images: torch.Tensor | None
    ) -> BatchFeature:
        return BatchFeature(data={})


class _CrossAttentionDiTStrategy(_ConditionedActionCoreStrategy):
    def build_vision_components(self, config: ConditionedGeneratorConfig) -> tuple[torch.nn.Module | None, torch.nn.Module | None]:
        vision_encoder = DinoV2Encoder(encoder=config.dinov2_encoder_name)

        if "vision" in config.generator_cfg.kv_sources:
            output_dim = config.generator_cfg.und_embedding_dim
        else:
            output_dim = config.generator_cfg.input_embedding_dim

        vision_proj = QFormerProjector(
            d_model=config.generator_cfg.input_embedding_dim,
            num_queries=config.generator_cfg.num_target_vision_tokens,
            num_heads=config.q_former_heads,
            num_layers=config.q_former_layers,
            dropout=config.q_former_dropout,
            input_dim=vision_encoder.emb_dim,
            output_dim=output_dim,
        )
        return vision_encoder, vision_proj

    def build_flow_model(self, config: ConditionedGeneratorConfig) -> torch.nn.Module:
        return CrossAttentionFlowMatchingGenerator(config.generator_cfg)

    def build_observation(
        self, generator: "ConditionedGenerator", images: torch.Tensor | None
    ) -> BatchFeature:
        return BatchFeature({"vision_tokens": generator._encode_vision_tokens(images)})


class _JointAttentionDiTStrategy(_ConditionedActionCoreStrategy):
    def build_flow_model(self, config: ConditionedGeneratorConfig) -> torch.nn.Module:
        return JointAttentionFlowMatchingGenerator(config.generator_cfg)


_ACTION_CORE_STRATEGIES: dict[str, type[_ConditionedActionCoreStrategy]] = {
    CONDITIONED_ACTION_CORE_CROSS_ATTENTION_DIT: _CrossAttentionDiTStrategy,
    CONDITIONED_ACTION_CORE_JOINT_ATTENTION_DIT: _JointAttentionDiTStrategy,
}


def _resolve_action_core_strategy(action_core: str) -> _ConditionedActionCoreStrategy:
    try:
        strategy_type = _ACTION_CORE_STRATEGIES[action_core]
    except KeyError as exc:
        raise ValueError(f"Unsupported Conditioned action_core={action_core!r}") from exc
    return strategy_type()


class ConditionedGenerator(PreTrainedModel):
    config_class = ConditionedGeneratorConfig
    supports_gradient_checkpointing = True

    def __init__(self, config: ConditionedGeneratorConfig):
        super().__init__(config)
        self.config = config
        self._action_core_strategy = _resolve_action_core_strategy(config.action_core)
        self.vision_encoder, self.vision_proj = self._action_core_strategy.build_vision_components(
            self.config
        )
        self.flow_model = self._action_core_strategy.build_flow_model(self.config)

    def _encode_vision_tokens(self, images: torch.Tensor | None) -> torch.Tensor:
        if images is None:
            raise ValueError(
                "Conditioned generator requires real generator_images history from the data adapter; "
                "a current frame must not be repeated as synthetic history."
            )
        if self.vision_encoder is None or self.vision_proj is None:
            raise RuntimeError("selected Conditioned action core does not use a generator image encoder")

        B, T, C, H, W = images.shape
        patch_size = self.vision_encoder.pretrained.patch_size
        H_patches = H // patch_size
        W_patches = W // patch_size
        assert H % patch_size == 0 and W % patch_size == 0, "Image height and width must be divisible by the DINOv2 patch size."

        history_images = images[:, :-1]
        current_image = images[:, -1:]

        history_vis_tokens = self.vision_encoder(history_images)
        history_vis_tokens = grid_pooling(history_vis_tokens, H_patches, W_patches, 4, 4)
        current_vis_tokens = self.vision_encoder(current_image)

        history_vis_tokens = history_vis_tokens.reshape(B, -1, history_vis_tokens.shape[-1])
        current_vis_tokens = current_vis_tokens.reshape(B, -1, current_vis_tokens.shape[-1])
        vis_tokens = torch.cat([history_vis_tokens, current_vis_tokens], dim=1)
        return self.vision_proj(vis_tokens)

    def forward(self,
                condition: BatchFeature, 
                images: torch.Tensor,
                action_input: BatchFeature,
                noise: torch.Tensor | None = None,
                sigmas: torch.Tensor | None = None,
                rtc_prefix_seeds: torch.Tensor | None = None,
               ) -> BatchFeature:
        """
        Forward pass of the ConditionedGenerator model.
        Args:
        - condition: BatchFeature containing conditioning information. condition.nav_embeddings with shape of (B, L, d_emb) is expected.
        
        - images: Tensor containing observation image data. Shape (B, T, C, H, W) is expected, where T is window size.
        
        - action_input: BatchFeature containing action input information. action.state action.action action.action_mask action.embodiment_id is expected. action.state shape is (B, T, d_state), action.action shape is (B, T, d_action), action.action_mask shape is (B, T, d_action), and action.embodiment_id shape is (B,).
        """
        return self.flow_model(
            condition=condition,
            observation=self._action_core_strategy.build_observation(self, images),
            action_input=action_input,
            noise=noise,
            sigmas=sigmas,
            rtc_prefix_seeds=rtc_prefix_seeds,
        )
    
    @torch.no_grad()
    def get_action(self,
                   condition: BatchFeature,
                   images: torch.Tensor,
                   action_input: BatchFeature,
                   num_inference_steps: int = None,
                   cfg_scale: float = None,
                   initial_noise: torch.Tensor | None = None,
                   action_prefix: torch.Tensor | None = None,
                   action_prefix_length: torch.Tensor | int | None = None,
                  ) -> BatchFeature:
        """
        Inference mode: Generate action predictions without calculating loss.
        
        Args:
        - condition: BatchFeature containing conditioning information. 
                     Expected keys: 'nav_embeddings'.
                     - condition.nav_embeddings: Tensor of shape (B, L, d_emb), representing navigation embeddings.
        
        - images: Tensor containing observation image data. 
                  Shape (B, T, C, H, W) is expected, where:
                  - B: Batch size
                  - T: Window size (temporal dimension)
                  - C: Number of channels
                  - H: Image height
                  - W: Image width
        
        - action_input: BatchFeature containing action input information.
                        Expected keys: 'state' and 'embodiment_id'.
                        - action.state: Tensor of shape (B, T, d_state), representing the state history.
                        - action.embodiment_id: Tensor of shape (B,), representing the embodiment ID.
        
        - num_inference_steps: (Optional) Number of denoising steps for inference. 
                               If None, uses the default value from configuration.
                               More steps generally imply more precise but slower generation.
        
        Returns:
        - BatchFeature containing 'action_pred'.
          - action_pred: Tensor of shape (B, action_horizon, action_dim), representing the predicted sequence of actions.
        """
        return self.flow_model.get_action(
            condition=condition,
            observation=self._action_core_strategy.build_observation(self, images),
            action_input=action_input,
            num_inference_steps=num_inference_steps,
            cfg_scale=cfg_scale,
            initial_noise=initial_noise,
            action_prefix=action_prefix,
            action_prefix_length=action_prefix_length,
        )
    

class ConditionedGeneratorForGoalConditioning(PreTrainedModel):
    config_class = ConditionedGeneratorConfig
    supports_gradient_checkpointing = True

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        from enactive.core.checkpoint.loading import validate_checkpoint_loading_info
        from enactive.modeling.models.conditioned.component_schema import (
            finalize_conditioned_generator_component_checkpoint,
        )

        finalize_conditioned_generator_component_checkpoint(pretrained_model_name_or_path)
        requested_loading_info = bool(kwargs.pop("output_loading_info", False))
        if bool(kwargs.get("ignore_mismatched_sizes", False)):
            raise ValueError(
                "Conditioned generator components require an exact tensor restore; "
                "ignore_mismatched_sizes=True is not supported"
            )
        model, loading_info = super().from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            output_loading_info=True,
            **kwargs,
        )
        validate_checkpoint_loading_info(
            loading_info,
            model_name=cls.__name__,
        )
        if requested_loading_info:
            return model, loading_info
        return model

    def __init__(self, config: ConditionedGeneratorConfig):
        super().__init__(config)
        self.config = config
        self.generator = ConditionedGenerator(config)
        # diffusion_model_cfg may be stored as a dict for serialization
        dm_cfg = config.generator_cfg.diffusion_model_cfg
        cross_attention_dim = dm_cfg["cross_attention_dim"] if isinstance(dm_cfg, dict) else dm_cfg.cross_attention_dim

        self.point_goal_proj = PointGoalEncoder(
            embed_dim=cross_attention_dim,
            num_tokens=config.num_condition_tokens,
        )

        self.image_goal_proj = ImageGoalEncoder(
            encoder=config.dinov2_encoder_name,
            num_tokens=config.num_condition_tokens,
            emb_dim=cross_attention_dim,
            q_former_layers=config.q_former_layers,
            q_former_heads=config.q_former_heads,
            dropout=config.q_former_dropout,
        )
    
    def _encode_goal(self, goal: BatchFeature, *, training: bool) -> BatchFeature:
        """Encode both goal modalities once; training owns mixing and dropout."""
        if "point" not in goal and "image" not in goal:
            raise ValueError("Goal must contain either 'point' or 'image' key.")
        point_tokens = self.point_goal_proj(goal["point"]) if "point" in goal else None
        image_tokens = None
        if "image" in goal:
            images = goal["image"]
            if images.ndim == 4:
                images = images.unsqueeze(1)
            image_tokens = self.image_goal_proj(images)

        if point_tokens is not None and image_tokens is not None:
            if training:
                choice = torch.randint(0, 3, (1,)).item()
                point_weight, image_weight = ((1.0, 0.0), (0.0, 1.0), (0.5, 0.5))[choice]
                tokens = point_tokens * point_weight + image_tokens * image_weight
            else:
                tokens = (point_tokens + image_tokens) / 2.0
        else:
            tokens = point_tokens if point_tokens is not None else image_tokens
        if training and torch.rand(1).item() < 0.15:
            tokens = tokens * 0.0
        return BatchFeature({"nav_embeddings": tokens})

    def forward(
        self,
        goal: BatchFeature,
        images: torch.Tensor,
        action_input: BatchFeature,
    ) -> BatchFeature:
        """Train from point goals ``[B, 4]`` and/or images ``[B, T, C, H, W]``."""
        return self.generator(
            condition=self._encode_goal(goal, training=self.training),
            images=images,
            action_input=action_input,
        )

    @torch.no_grad()
    def get_action(
        self,
        goal: BatchFeature,
        images: torch.Tensor,
        action_input: BatchFeature,
        num_inference_steps: int | None = None,
        cfg_scale: float | None = None,
    ) -> BatchFeature:
        """Sample actions, averaging point and image conditions when both exist."""
        return self.generator.get_action(
            condition=self._encode_goal(goal, training=False),
            images=images,
            action_input=action_input,
            num_inference_steps=num_inference_steps,
            cfg_scale=cfg_scale,
        )
