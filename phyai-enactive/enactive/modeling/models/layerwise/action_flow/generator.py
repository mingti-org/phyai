import torch
from transformers import BatchFeature
from transformers import PreTrainedModel

from enactive.modeling.components.generator_memory.ttt import GeneratorMemoryState
from enactive.modeling.models.layerwise.action_flow.generator_config import ActionFlowGeneratorConfig
from enactive.modeling.models.layerwise.action_flow.flow_matching_generator import LayerwiseFlowMatchingGenerator


class ActionFlowGenerator(PreTrainedModel):
    """Action-flow generator that reads packed VLM und context directly."""

    config_class = ActionFlowGeneratorConfig
    supports_gradient_checkpointing = True

    def __init__(self, config: ActionFlowGeneratorConfig):
        super().__init__(config)
        self.config = config

        self.flow_model = LayerwiseFlowMatchingGenerator(self.config.generator_cfg)

    def bind_vlm(self, vlm_model, refresh_generator: bool = False, decoder_adapter=None) -> None:
        self.flow_model.bind_vlm(
            vlm_model,
            refresh_generator=refresh_generator,
            decoder_adapter=decoder_adapter,
        )

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict | None = None) -> None:
        self.flow_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs)
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self) -> None:
        super().gradient_checkpointing_disable()
        self.flow_model.gradient_checkpointing_disable()

    def initial_fast_state(
        self, batch_size: int, *, device: torch.device | str | None = None,
    ) -> GeneratorMemoryState:
        return self.flow_model.initial_fast_state(batch_size, device=device)

    def forward(
        self,
        condition: BatchFeature,
        images: torch.Tensor,
        action_input: BatchFeature,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        noise_seeds: torch.Tensor | None = None,
        time_seeds: torch.Tensor | None = None,
        rtc_prefix_seeds: torch.Tensor | None = None,
        return_pred_velocity: bool = False,
        return_loss_per_sample: bool = False,
        *,
        memory_state: GeneratorMemoryState | None = None,
        memory_active_mask: torch.Tensor | None = None,
        memory_temporal_position: torch.Tensor | None = None,
        memory_create_graph: bool = False,
        memory_bypass: bool = False,
        action_loss_sample_mask: torch.Tensor | None = None,
    ) -> BatchFeature:
        del images
        return self.flow_model(
            condition=condition,
            observation=BatchFeature({}),
            action_input=action_input,
            noise=noise,
            time=time,
            noise_seeds=noise_seeds,
            time_seeds=time_seeds,
            rtc_prefix_seeds=rtc_prefix_seeds,
            return_pred_velocity=return_pred_velocity,
            return_loss_per_sample=return_loss_per_sample,
            memory_state=memory_state,
            memory_active_mask=memory_active_mask,
            memory_temporal_position=memory_temporal_position,
            memory_create_graph=memory_create_graph,
            memory_bypass=memory_bypass,
            action_loss_sample_mask=action_loss_sample_mask,
        )

    @torch.no_grad()
    def get_action(
        self,
        condition: BatchFeature,
        images: torch.Tensor,
        action_input: BatchFeature,
        num_inference_steps: int = None,
        cfg_scale: float = None,
        initial_noise: torch.Tensor | None = None,
        action_prefix: torch.Tensor | None = None,
        action_prefix_length: torch.Tensor | int | None = None,
        action_prefix_strategy: str | None = None,
        *,
        memory_state: GeneratorMemoryState | None = None,
        memory_active_mask: torch.Tensor | None = None,
        memory_temporal_position: torch.Tensor | None = None,
        memory_valid_action_dim: int | None = None,
        memory_bypass: bool = False,
    ) -> BatchFeature:
        del images
        return self.flow_model.get_action(
            condition=condition,
            observation=BatchFeature({}),
            action_input=action_input,
            num_inference_steps=num_inference_steps,
            cfg_scale=cfg_scale,
            initial_noise=initial_noise,
            action_prefix=action_prefix,
            action_prefix_length=action_prefix_length,
            action_prefix_strategy=action_prefix_strategy,
            memory_state=memory_state,
            memory_active_mask=memory_active_mask,
            memory_temporal_position=memory_temporal_position,
            memory_valid_action_dim=memory_valid_action_dim,
            memory_bypass=memory_bypass,
        )
