"""Select the training entry point from the source recipe before parsing its options."""

from __future__ import annotations

import argparse
from pathlib import Path

from enactive.core.config.training_recipe import OFFLINE_ACTOR_CRITIC

from ..core.config import StoreOnce, load_yaml, selected_runtime_recipe
from ..core.errors import CliError
from ..core.paths import find_repo_root
from ..core.presets import PresetResolver
from . import rl


def _add_source(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, action=StoreOnce, metavar="YAML", help="训练作业或 Runtime YAML。")
    source.add_argument("--runtime", action=StoreOnce, metavar="RUNTIME", help="训练 Runtime preset 或 YAML。")
    parser.add_argument("--runtime-config", action=StoreOnce, metavar="YAML",
                        help="显式 Runtime YAML。兼容 SFT 调用中对 --runtime preset 的覆盖。")


def _recipe_kind(config: dict, path: Path) -> str:
    recipe = selected_runtime_recipe(config, path)
    actor_job = "validation_episodes" in config
    offline_job = bool({"rl_config", "prepare", "objective", "critic_input_projection"} & config.keys()) or (
        not actor_job and {"features", "output_dir"} <= config.keys()
    )
    online_job = "algorithm" in config or "env" in config
    runtime_source = recipe is not None or ("runtime" in config and not online_job)
    if sum((online_job, runtime_source, offline_job, actor_job)) > 1:
        raise CliError(f"{path}: conflicting training contracts in the same YAML")
    if online_job:
        algorithm = config.get("algorithm")
        if not isinstance(algorithm, dict) or not isinstance(algorithm.get("name"), str) or not algorithm["name"].strip():
            raise CliError(f"{path}: online training requires algorithm.name")
        return "online"
    if recipe is not None:
        return recipe
    if offline_job:
        return OFFLINE_ACTOR_CRITIC
    if actor_job:
        return "actor"
    if not config or "model" in config or "datasets" in config:
        raise CliError(f"{path}: --config requires a training recipe. Select Model and Data with --model and --data")
    from enactive.training.sft.cli_config import flatten_config_mapping

    try:
        flatten_config_mapping(config, scope="runtime")
    except ValueError as exc:
        raise CliError(f"{path}: {exc}") from exc
    return "sft"


def _overview(parser, operations, *, prepare: bool) -> None:
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    _add_source(parser)
    if prepare:
        parser.description = "按配方准备冻结特征。用 --config YAML --help 查看这份配方的参数。"
        parser.epilog = "enactive train prepare --runtime RUNTIME --init POLICY --data DATA --annotations FILE --output CACHE"
    else:
        parser.description = "按配置启动训练。用 --config YAML --help 查看这份配方的参数。"
        parser.usage = "%(prog)s [MODEL DATA] [--config YAML | --runtime RUNTIME] [options]"
        parser.epilog = (
            "训练示例\n"
            "  enactive train MODEL DATA --runtime RUNTIME --init POLICY\n"
            "  enactive train --config ONLINE_JOB.yaml\n"
            "  enactive train --model pi05-rlt-actor-critic --runtime rlt-offline-actor-critic"
            " --init POLICY --features CACHE --output DIR\n\n"
            "数据准备\n  enactive train prepare --help\n\n"
            "作业管理与评估\n  " + ", ".join(operations)
        )
    parser.print_help()
    parser.exit()


def _register_recipe(parser, kind: str, config: dict, *, prepare: bool) -> None:
    if prepare:
        if kind == OFFLINE_ACTOR_CRITIC:
            rl.register_offline_actor_critic_prepare(parser)
        elif kind == "online" and config["algorithm"]["name"] == "rlt_ac":
            rl.register_actor_prepare(parser)
        else:
            raise CliError(f"train prepare requires an {OFFLINE_ACTOR_CRITIC} Runtime or a frozen-feature RLT job")
    elif kind == "online":
        rl.register_launch(parser)
    elif kind == OFFLINE_ACTOR_CRITIC:
        rl.register_offline_actor_critic_fit(parser, config=config)
    elif kind == "actor":
        parser.set_defaults(func=rl.actor_initialization, actor_init_command="train")
    else:
        from . import sft

        sft.register_fit(parser)


def parse_known_args(parser: argparse.ArgumentParser, argv: list[str], *, repo: Path | None, legacy_rl: bool):
    first = argv[0] if argv else None
    if legacy_rl and first not in {"bc-mc", "actor-init"}:
        rl.register(parser, legacy=True)
        return parser.parse_known_args(["run", *argv[1:]] if first == "train" else argv)
    if first in {"rl", "bc-mc", "actor-init"}:
        parser.prog += f" {first}"
        if first == "rl":
            rl.register(parser, legacy=True)
        elif first == "bc-mc":
            rl.register_legacy_bc_mc(parser)
        else:
            rl.register_actor_init(parser)
        return parser.parse_known_args(argv[1:])

    operations = argparse.ArgumentParser(prog=parser.prog, allow_abbrev=False)
    choices = rl.register(operations)
    if first in choices:
        return operations.parse_known_args(argv)
    prepare = first == "prepare"
    if prepare or first == "sft":
        argv = argv[1:]
    if prepare:
        parser.prog += " prepare"

    probe = argparse.ArgumentParser(prog=parser.prog, add_help=False, allow_abbrev=False)
    _add_source(probe)
    source, _ = probe.parse_known_args(argv)
    if source.config is not None and source.runtime_config is not None:
        probe.error("choose --config or --runtime-config")
    runtime = source.runtime_config if source.runtime_config is not None else source.runtime
    config, kind, path = {}, "sft", None
    if source.config is not None or runtime is not None:
        root = find_repo_root(repo)
        if runtime is not None:
            path = PresetResolver(root).resolve("runtime", runtime).path
        else:
            path = (root / source.config.expanduser()).resolve()
        config = load_yaml(path)
        kind = _recipe_kind(config, path)
        is_runtime = kind == "sft" or (kind == OFFLINE_ACTOR_CRITIC and "runtime" in config)
        if runtime is not None and not is_runtime:
            raise CliError(f"{path}: --runtime selects a Training Runtime. Use --config for a training job")
        if source.runtime is not None and source.runtime_config is not None and kind != "sft":
            probe.error("choose a single Training Runtime for this recipe")
        if first == "sft" and kind != "sft":
            raise CliError(f"{path}: the legacy 'sft' command requires a supervised training Runtime")
    elif {"--help", "-h"}.intersection(argv):
        _overview(parser, choices, prepare=prepare)

    _add_source(parser)
    _register_recipe(parser, kind, config, prepare=prepare)
    args, extras = parser.parse_known_args(argv)
    if kind == "sft":
        args.runtime = path
    else:
        args.config, args.runtime = path, None
    return args, extras
