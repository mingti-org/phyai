import warnings
warnings.simplefilter("ignore", UserWarning)

import os
import sys
from dataclasses import dataclass, field
from typing import Optional, List


from transformers import (
    HfArgumentParser,
    TrainingArguments,
    set_seed,
)
from enactive.data.vla import build_goal_conditioned_generator_data

from enactive.modeling.models.conditioned.generator_model import ConditionedGeneratorForGoalConditioning
from enactive.modeling.models.conditioned.component_schema import (
    build_conditioned_generator_component_manifest,
    finalize_conditioned_generator_component_checkpoint,
    write_conditioned_generator_component_manifest,
)
from transformers.trainer_utils import get_last_checkpoint
from enactive.training.sft.generator_collator import ConditionedGeneratorDataCollator
from enactive.modeling.models.conditioned.training_checkpoint import (
    append_conditioned_generator_checkpoint_callbacks,
)
from enactive.core.common.rank_logging import configure_training_process_logging, rank0_print
from enactive.training.sft.cli_config import expand_yaml_config_args
from enactive.training.sft.args import TrainingRuntimeArguments
from enactive.training.sft.vla_trainer import VLACoTrainer
from enactive.training.sft.runtime_config import TrainerRuntimeConfig
from enactive.core.common.dtype import materialize_model_parameter_precision
from enactive.training.sft.precision import configure_training_precision, validate_model_parameter_precision


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune.
    """
    disable_xformers: bool = field(default=True, metadata={"help": "Whether to disable xformers in DINOv2."})
    action_dim: int = field(default=32, metadata={"help": "Padded action dimension required by the generator checkpoint."})


@dataclass
class DataArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """
    dataset_path: List[str] = field(metadata={"help": "The path to the dataset.", "nargs": "+"})
    data_config_name: str = field(default="enactive_dit_n1", metadata={"help": "The name of the data config to use."})
    memory_size: int = field(default=8, metadata={"help": "Memory size for video history."})
    memory_step: int = field(default=4, metadata={"help": "Step size for video history."})
    goal_step: int = field(default=38, metadata={"help": "Step size for goal."})
    image_size: int = field(default=224, metadata={"help": "Image size for training."})
    num_goal_images: int = field(default=4, metadata={"help": "Number of goal images to consider (including the final goal image and the start image)."})
    action_horizon: int = field(default=32, metadata={"help": "Target action horizon after interpolation."})
    key_action_horizon: int = field(default=8, metadata={"help": "Raw key action horizon before interpolation for CE/seg_ce style data configs."})
    use_absolute_trajectory: bool = field(
        default=False,
        metadata={"help": "If true, learn absolute trajectory (abs_pose); if false, learn relative trajectory (delta_pose, default)."},
    )


@dataclass
class EnactiveTrainingArguments(TrainingArguments):
    init: Optional[str] = field(default=None, metadata={"help": "Prepared generator component checkpoint"})
    output_dir: str = field(default="./checkpoints/flow-generator-test", metadata={"help": "The output directory where the model predictions and checkpoints will be written."})
    per_device_train_batch_size: int = field(default=64, metadata={"help": "Batch size per GPU/TPU core/CPU for training."})
    
    gradient_accumulation_steps: int = field(default=4, metadata={"help": "Number of updates steps to accumulate before performing a backward/update pass."})
    
    dataloader_num_workers: int = field(default=4, metadata={"help": "Number of subprocesses to use for data loading."})
    dataloader_pin_memory: bool = field(default=False, metadata={"help": "Whether to pin memory in DataLoader."})
    dataloader_prefetch_factor: Optional[int] = field(default=4, metadata={"help": "Number of batches prefetched by each worker."})
    dataloader_persistent_workers: bool = field(default=True, metadata={"help": "Whether to use persistent workers in DataLoader."})
        
    optim: str = field(default="adamw_torch", metadata={"help": "Optimizer type."})
    adam_beta1: float = field(default=0.95, metadata={"help": "Adam beta1."})
    adam_beta2: float = field(default=0.999, metadata={"help": "Adam beta2."})
    adam_epsilon: float = field(default=1e-8, metadata={"help": "Adam epsilon."})
    learning_rate: float = field(default=1e-4, metadata={"help": "Learning rate."})
    weight_decay: float = field(default=0.01, metadata={"help": "Weight decay."})
    warmup_ratio: float = field(default=0.1, metadata={"help": "Warmup ratio."})
    lr_scheduler_type: str = field(default="cosine", metadata={"help": "LR scheduler type."})
    
    save_strategy: str = field(default="steps", metadata={"help": "The checkpoint save strategy to use."})
    max_steps: int = field(default=1000000, metadata={"help": "Total number of training steps to perform."})
    num_train_epochs: int = field(default=1, metadata={"help": "Total number of training epochs to perform."})
    save_total_limit: int = field(default=10, metadata={"help": "Limit the total amount of checkpoints."})
    save_steps: int = field(default=1000, metadata={"help": "Save checkpoint every X updates steps."})
    logging_steps: int = field(default=2, metadata={"help": "Log every X updates steps."})
    report_to: Optional[List[str]] = field(default_factory=lambda: ["all"], metadata={"help": "The list of integrations to report the results and logs to."})
    logging_dir: Optional[str] = field(default="./logs", metadata={"help": "Tensorboard log dir."})
    
    seed: int = field(default=42, metadata={"help": "Random seed for initialization."})
    do_eval: bool = field(default=False, metadata={"help": "Whether to run evaluation during training."})
    ddp_find_unused_parameters: bool = field(default=False, metadata={"help": "Whether to find unused parameters in DDP."})
    ddp_bucket_cap_mb: int = field(default=100, metadata={"help": "DDP bucket size in MB."})
    torch_compile_mode: Optional[str] = field(default=None, metadata={"help": "Torch compile mode."})
    
    remove_unused_columns: bool = field(default=False, metadata={"help": "Whether to remove unused columns from the dataset."})

    tune_goal_encoder: bool = field(default=True, metadata={"help": "Whether to fine-tune the goal encoder."})

    tune_vision_encoder: bool = field(default=False, metadata={"help": "Whether to fine-tune the vision encoder."})

    tune_vision_proj: bool = field(default=True, metadata={"help": "Whether to fine-tune the vision projection layer."})

    tune_generator_projector: bool = field(default=True, metadata={"help": "Whether to fine-tune the generator projector."})

    tune_generator_diffusion_model: bool = field(default=True, metadata={"help": "Whether to fine-tune the generator diffusion model."})


def print_trainable_parameters_size(model: ConditionedGeneratorForGoalConditioning):
    trainable_params = 0
    all_params = 0
    for param in model.parameters():
        num_params = param.numel()
        all_params += num_params
        if param.requires_grad:
            trainable_params += num_params
    rank0_print(f"Trainable parameters: {trainable_params / all_params * 100:.2f}% ({trainable_params / 2**20:.2f}M / {all_params / 2**20:.2f}M)")


def set_training_parameters(model: ConditionedGeneratorForGoalConditioning, training_args: EnactiveTrainingArguments):
    for name, param in model.point_goal_proj.named_parameters():
        param.requires_grad = training_args.tune_goal_encoder if "mask_token" not in name else False # NOTE: see vision.py line 70
    
    for name, param in model.image_goal_proj.named_parameters():
        param.requires_grad = training_args.tune_goal_encoder if "mask_token" not in name else False # NOTE: see vision.py line 70

    
    for name, param in model.generator.vision_encoder.named_parameters():
        param.requires_grad = training_args.tune_vision_encoder if "mask_token" not in name else False # NOTE: see vision.py line 70

    for _, param in model.generator.vision_proj.named_parameters():
        param.requires_grad = training_args.tune_vision_proj
    
    model.generator.flow_model.set_trainable_parameters(
        tune_projector=training_args.tune_generator_projector,
        tune_diffusion_model=training_args.tune_generator_diffusion_model,
    )


def main():
    # 1. Parse arguments
    parser = HfArgumentParser(
        (ModelArguments, DataArguments, TrainingRuntimeArguments, EnactiveTrainingArguments)
    )
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        model_args, data_args, runtime_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, runtime_args, training_args = parser.parse_args_into_dataclasses(
            args=expand_yaml_config_args(sys.argv[1:])
        )

    configure_training_process_logging(int(os.environ.get("RANK", training_args.local_rank if training_args.local_rank != -1 else 0)))
    assert training_args.ddp_find_unused_parameters is False, "We set find_unused_parameters to False for DDP training."
    precision = configure_training_precision(
        training_args,
        runtime_args.compute_precision,
        runtime_args.parameter_precision,
        runtime_args.optimizer_precision,
        parameter_precision_overrides=runtime_args.parameter_precision_overrides,
        requested_reduction=runtime_args.reduction_precision,
        requested_export=runtime_args.export_precision,
    )
    runtime_args.compute_precision = precision.compute_precision
    runtime_args.parameter_precision = precision.parameter_precision
    runtime_args.optimizer_precision = precision.optimizer_precision
    runtime_args.reduction_precision = precision.reduction_precision
    runtime_args.export_precision = precision.export_precision
    eval_strategy = getattr(training_args, "eval_strategy", getattr(training_args, "evaluation_strategy", "no"))
    eval_strategy = str(getattr(eval_strategy, "value", eval_strategy)).lower()
    if bool(getattr(training_args, "do_eval", False)) or eval_strategy != "no":
        raise ValueError(
            "conditioned_generator training has no evaluation dataset; set do_eval=false and eval_strategy=no"
        )
    rank0_print(
        "Conditioned generator precision: "
        f"compute={precision.compute_precision} ({precision.compute_dtype}), "
        f"parameters={precision.parameter_precision} ({precision.parameter_dtype}), "
        f"optimizer={precision.optimizer_precision} ({precision.optimizer_dtype}), "
        f"accelerator={precision.accelerator_mixed_precision}"
    )
    
    # 2. Setup logging
    # (Optional but recommended)
    
    # 3. Set seed
    set_seed(training_args.seed)

    # 4. Prepare Dataset
    # Define modality configs
    use_absolute_trajectory_raw = getattr(data_args, "use_absolute_trajectory", False)
    if isinstance(use_absolute_trajectory_raw, str):
        use_absolute_trajectory = use_absolute_trajectory_raw.strip().lower() in ("true", "1", "yes", "y", "on")
    else:
        use_absolute_trajectory = bool(use_absolute_trajectory_raw)
    traj_repr = "chunk_anchor" if use_absolute_trajectory else "step_delta"
    component_manifest_payload = build_conditioned_generator_component_manifest(
        trajectory_representation=traj_repr,
        action_horizon=int(data_args.action_horizon),
    )

    data_build = build_goal_conditioned_generator_data(
        dataset_paths=list(data_args.dataset_path),
        data_config_name=data_args.data_config_name,
        metadata={
            "memory_size": data_args.memory_size,
            "memory_step": data_args.memory_step,
            "goal_step": data_args.goal_step,
            "image_size": data_args.image_size,
            "num_goal_images": data_args.num_goal_images,
            "key_action_horizon": int(data_args.key_action_horizon),
        },
        action_horizon=int(data_args.action_horizon),
        trajectory_representation=traj_repr,
        seed=int(training_args.seed),
    )
    dataset = data_build.train_dataset
    norm_stats = data_build.norm_stats
    # 5. Prepare Model
    resume = training_args.resume_from_checkpoint
    if isinstance(resume, str) and resume.lower() in {"false", "off", "none"}:
        resume = None
    if resume is True or str(resume).lower() == "true":
        resume = get_last_checkpoint(training_args.output_dir)
        if not resume:
            raise ValueError(f"No resumable checkpoint under {training_args.output_dir}")
    if bool(resume) == bool(training_args.init):
        raise ValueError("Specify exactly one of --init or --resume-from-checkpoint")
    model = ConditionedGeneratorForGoalConditioning.from_pretrained(
        resume or training_args.init,
        torch_dtype=precision.parameter_dtype,
    )
    materialize_model_parameter_precision(
        model,
        precision.parameter_precision,
        runtime_args.parameter_precision_overrides,
    )
    validate_model_parameter_precision(
        model,
        parameter_precision=precision.parameter_precision,
        parameter_precision_overrides=runtime_args.parameter_precision_overrides,
    )
    checkpoint_action_dim = int(model.config.generator_cfg.action_dim)
    if checkpoint_action_dim != int(model_args.action_dim):
        raise ValueError(
            "Conditioned generator action_dim differs from the model config contract: "
            f"checkpoint={checkpoint_action_dim}, requested={model_args.action_dim}"
        )
    model.config._name_or_path = ""
    model.config.trajectory_representation = traj_repr
    model.config.action_horizon = int(data_args.action_horizon)
    if hasattr(model.generator, "config"):
        generator_cfg = getattr(model.generator.config, "generator_cfg", None)
        if generator_cfg is not None:
            setattr(generator_cfg, "action_horizon", int(data_args.action_horizon))
    if hasattr(model.generator, "flow_model"):
        model.generator.flow_model.config.action_horizon = int(data_args.action_horizon)
        model.generator.flow_model.action_horizon = int(data_args.action_horizon)
    
    if model_args.disable_xformers:
        # Disable xformers in DINOv2 to avoid CUDA errors
        import enactive.modeling.models.conditioned.encoder.depth_anything_v2.dinov2_layers.attention as dinov2_attn
        dinov2_attn.XFORMERS_AVAILABLE = False
        rank0_print("Disabled xformers in DINOv2 Attention")

        import enactive.modeling.models.conditioned.encoder.depth_anything_v2.dinov2_layers.block as dinov2_block
        dinov2_block.XFORMERS_AVAILABLE = False
        rank0_print("Disabled xformers in DINOv2 Block")

    set_training_parameters(model, training_args)
    print_trainable_parameters_size(model)

    model.generator.flow_model.set_flow_matching_norm_stats(norm_stats)

    
    # 6. Initialize Trainer
    trainer = VLACoTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=ConditionedGeneratorDataCollator(),
        trainer_runtime_config=TrainerRuntimeConfig(
            compute_precision=precision.compute_precision,
            parameter_precision=precision.parameter_precision,
            optimizer_precision=precision.optimizer_precision,
            reduction_precision=precision.reduction_precision,
            export_precision=precision.export_precision,
            parameter_precision_overrides=runtime_args.parameter_precision_overrides,
        ),
    )
    manifest_writer, _ = append_conditioned_generator_checkpoint_callbacks(
        trainer,
        component_manifest_payload,
    )
    
    # 7. Train
    trainer.train(resume_from_checkpoint=resume)
    
    # 8. Save
    trainer.save_model()
    trainer.save_state()
    if trainer.is_world_process_zero():
        final_manifest_payload = {
            **manifest_writer.manifest_payload,
            "global_step": int(trainer.state.global_step),
        }
        write_conditioned_generator_component_manifest(
            training_args.output_dir,
            final_manifest_payload,
        )
        finalize_conditioned_generator_component_checkpoint(
            training_args.output_dir,
            recursive=False,
        )

if __name__ == "__main__":
    main()
