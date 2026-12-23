"""Native FastWAM policy."""

from phyai.models.fastwam.vae_fastwam import WanFrameEncoder
from phyai.models.fastwam.main_fastwam import FastWAMArgs, FastWAMEntry
from phyai.models.fastwam.text_fastwam import FastWAMTextConfig, FastWAMTextEncoder
from phyai.models.fastwam.weights_fastwam import load_fastwam_weights
from phyai.models.fastwam.modeling_fastwam import FastWAMModel
from phyai.models.fastwam.requests_fastwam import FastWAMResult, FastWAMRequest
from phyai.models.fastwam.scheduler_fastwam import FastWAMScheduler
from phyai.models.fastwam.model_runner_fastwam import FastWAMRunner
from phyai.models.fastwam.configuration_fastwam import FastWAMConfig

__all__ = [
    "FastWAMArgs",
    "FastWAMConfig",
    "FastWAMEntry",
    "FastWAMModel",
    "FastWAMRequest",
    "FastWAMResult",
    "FastWAMRunner",
    "FastWAMScheduler",
    "FastWAMTextConfig",
    "FastWAMTextEncoder",
    "WanFrameEncoder",
    "load_fastwam_weights",
]
