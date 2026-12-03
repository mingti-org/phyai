"""Checkpoint configuration for Xiaomi Robotics U1 ScanAR."""

from dataclasses import dataclass

from phyai.models.configuration import PretrainedConfig


@dataclass(frozen=True)
class U1Config(PretrainedConfig):
    model_type: str = "qwen3"
    decoding: str = "scanar"
    hidden_size: int = 5120
    intermediate_size: int = 25600
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    rope_scaling: dict | None = None
    hidden_act: str = "silu"
    attention_bias: bool = False
    tie_word_embeddings: bool = False

    vocab_size: int = 282926
    pad_token_id: int = 151643
    bos_token_id: int = 151849
    eos_token_id: int = 151850
    boi_token_id: int = 151852
    img_token_id: int = 151851
    eoi_token_id: int = 151853
    eol_token_id: int = 151846
    eof_token_id: int = 151847
    visual_token_offset: int = 151854
    visual_vocab_size: int = 131072

    nested_sources = {
        "boi_token_id": "image_token_ids.boi",
        "img_token_id": "image_token_ids.img",
        "eoi_token_id": "image_token_ids.eoi",
        "eol_token_id": "image_token_ids.eol",
        "eof_token_id": "image_token_ids.eof",
        "visual_token_offset": "image_token_ids.visual_token_offset",
        "visual_vocab_size": "image_token_ids.visual_vocab_size",
    }

    def __post_init__(self) -> None:
        if self.model_type != "qwen3" or self.decoding != "scanar":
            raise ValueError("Expected a Qwen3 U1 ScanAR checkpoint.")
        if (
            self.rope_scaling is not None
            or self.hidden_act != "silu"
            or self.tie_word_embeddings
        ):
            raise ValueError("U1 requires unscaled RoPE, SiLU and an untied LM head.")
        if (
            min(
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.max_position_embeddings,
                self.rms_norm_eps,
                self.rope_theta,
            )
            <= 0
        ):
            raise ValueError(
                "U1 model dimensions, RMSNorm epsilon and RoPE base must be positive."
            )
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError(
                "U1 requires divisible GQA head counts and an even RoPE head dimension."
            )
        if (
            self.visual_vocab_size <= 0
            or self.visual_token_offset + self.visual_vocab_size != self.vocab_size
        ):
            raise ValueError(
                "The visual vocabulary must occupy the tail of the LM vocabulary."
            )
        controls = (
            self.pad_token_id,
            self.bos_token_id,
            self.eos_token_id,
            self.img_token_id,
            self.boi_token_id,
            self.eoi_token_id,
            self.eol_token_id,
            self.eof_token_id,
        )
        if len(set(controls)) != len(controls) or not all(
            0 <= t < self.visual_token_offset for t in controls
        ):
            raise ValueError(
                "U1 control token IDs must be distinct and precede the visual vocabulary."
            )
