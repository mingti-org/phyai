from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from huggingface_hub import snapshot_download

from enactive.core.checkpoint.schema import checkpoint_model_family
from enactive.modeling.ops.config import normalize_operators
from enactive.modeling.ops.attention_spec import ATTENTION_SCALED_DOT_PRODUCT_SDPA

from .errors import CliError
from .output import emit, table
from .paths import python_executable
from .process import quote_cmd, run_process


COSMOS3_PROFILE = "cosmos3-nano-video"
COSMOS3_REPO_ID = "nvidia/Cosmos3-Nano"
COSMOS3_REVISION = "03c14e74a6ddb51985d614b75d70f2443efc6a05"
COSMOS3_SOURCE_URL = "https://huggingface.co/nvidia/Cosmos3-Nano"
COSMOS3_LICENSE_URL = "https://huggingface.co/nvidia/Cosmos3-Nano#license"
COSMOS3_ALLOW_PATTERNS = (
    "README.md",
    "LICENSE",
    "config.json",
    "model_index.json",
    "transformer/*",
    "vae/*",
    "text_tokenizer/*",
)
COSMOS3_PROMPT_PATH = "scripts/configs/prompts/video_generation.py"
COSMOS3_PROMPT = "A mobile robot navigates a warehouse aisle and stops at a shelf."
COSMOS3_NUM_FRAMES = 49
COSMOS3_HEIGHT = 480
COSMOS3_WIDTH = 720
COSMOS3_STEPS = 35
COSMOS3_GUIDANCE_SCALE = 6.0
COSMOS3_FPS = 24
COSMOS3_SEED = 1234
COSMOS3_DTYPE = "bfloat16"
COSMOS3_OPERATORS = {"mot_attention": ATTENTION_SCALED_DOT_PRODUCT_SDPA}
COSMOS3_DECODED_FRAMES_SHA256 = "e6472947d0c9b915fe1b9e89a2ffc33bc363df6b75ae5b6ac7f3f82857fc7bb6"


@dataclass(frozen=True)
class GoldenPathLayout:
    workspace: Path
    source: Path
    checkpoint: Path
    results: Path

    @property
    def manifest(self) -> Path:
        return self.workspace / "golden_path.json"

    @property
    def run_manifest(self) -> Path:
        return self.results / "run.json"

    @property
    def video(self) -> Path:
        return self.results / "enactive_demo.mp4"


def _layout(workspace: str | Path, source_dir: str | Path | None = None) -> GoldenPathLayout:
    workspace_path = Path(workspace).expanduser().resolve()
    source = Path(source_dir).expanduser().resolve() if source_dir else workspace_path / "source"
    return GoldenPathLayout(
        workspace=workspace_path,
        source=source,
        checkpoint=workspace_path / "checkpoint",
        results=workspace_path / "results",
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise CliError(f"{label} 不存在: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CliError(f"无法读取 {label}: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CliError(f"{label} 必须是 JSON object: {path}")
    return payload


def _require_profile(profile: str) -> None:
    if profile != COSMOS3_PROFILE:
        raise CliError(
            f"未知 Golden Path: {profile!r}; 当前可执行 profile: {COSMOS3_PROFILE}. "
            "运行 'enactive model golden-path list' 查看详情。"
        )


def list_golden_paths(args) -> int:
    payload = {
        "golden_paths": [
            {
                "name": COSMOS3_PROFILE,
                "status": "ready",
                "source": COSMOS3_SOURCE_URL,
                "checkpoint": COSMOS3_REPO_ID,
                "task": "Reproduce the canonical 49-frame Cosmos3 enactive_demo.mp4 from a text prompt",
                "hardware": "NVIDIA GPU; BF16 checkpoint is roughly 30+ GB before Enactive conversion",
            },
            {
                "name": "openpi-pi05-libero",
                "status": "evaluation-pending",
                "source": "gs://openpi-assets/checkpoints/pi05_libero",
                "checkpoint": "OpenPI pi0.5 LIBERO",
                "task": "LIBERO observation-to-action policy evaluation",
                "hardware": "NVIDIA GPU (>8 GB upstream guidance) plus LIBERO/MuJoCo",
                "blocker": (
                    "The raw observation/action transforms and OpenPI websocket contract are implemented; the full "
                    "four-suite 30k benchmark must finish before this profile can be marked ready."
                ),
            },
        ]
    }
    rows = [
        (item["name"], item["status"], item["checkpoint"], item["task"])
        for item in payload["golden_paths"]
    ]
    emit(args, payload, table(("name", "status", "checkpoint", "task"), rows))
    return 0


def _setup_plan(args, layout: GoldenPathLayout) -> list[list[str | Path]]:
    convert_cmd: list[str | Path] = [
        python_executable(args.repo),
        "-m",
        "enactive.modeling.models.layerwise.video_action_flow.init_export",
        "--reference-path",
        layout.source,
        "--output-dir",
        layout.checkpoint,
        "--max-shard-size",
        args.max_shard_size,
        "--action-dim",
        "64",
        "--action-horizon",
        "1",
        "--domain-name",
        "camera_pose",
    ]
    return [convert_cmd]


def setup_golden_path(args) -> int:
    _require_profile(args.profile)
    layout = _layout(args.workspace, args.source_dir)
    revision = str(args.revision)
    commands = _setup_plan(args, layout)

    if args.dry_run:
        payload = {
            "profile": args.profile,
            "workspace": layout.workspace,
            "source": layout.source,
            "checkpoint": layout.checkpoint,
            "download": None
            if args.source_dir
            else {
                "repo_id": COSMOS3_REPO_ID,
                "revision": revision,
                "allow_patterns": list(COSMOS3_ALLOW_PATTERNS),
            },
            "commands": [[str(part) for part in cmd] for cmd in commands],
            "dry_run": True,
        }
        lines = [
            f"profile: {args.profile}",
            f"workspace: {layout.workspace}",
            (
                f"source: reuse {layout.source}"
                if args.source_dir
                else f"download: {COSMOS3_REPO_ID}@{revision} -> {layout.source}"
            ),
            *[f"cmd: {quote_cmd(cmd)}" for cmd in commands],
        ]
        emit(args, payload, "\n".join(lines))
        return 0

    if args.force:
        if layout.checkpoint.exists():
            shutil.rmtree(layout.checkpoint)
        if layout.manifest.exists():
            layout.manifest.unlink()
    elif layout.checkpoint.exists() or layout.manifest.exists():
        raise CliError(f"Golden Path 已 setup: {layout.workspace}; 使用 --force 重建 checkpoint")

    layout.workspace.mkdir(parents=True, exist_ok=True)
    if args.source_dir:
        required = (layout.source / "transformer", layout.source / "vae", layout.source / "text_tokenizer")
        missing = [path for path in required if not path.is_dir()]
        if missing:
            raise CliError(f"--source-dir 不是完整 Cosmos3 snapshot，缺少: {', '.join(map(str, missing))}")
    else:
        try:
            snapshot_download(
                repo_id=COSMOS3_REPO_ID,
                revision=revision,
                local_dir=layout.source,
                allow_patterns=list(COSMOS3_ALLOW_PATTERNS),
            )
        except Exception as exc:
            raise CliError(
                f"下载 {COSMOS3_REPO_ID}@{revision} 失败: {exc}. "
                "需要时先接受模型 license，并设置 HF_TOKEN。"
            ) from exc

    for cmd in commands:
        code = run_process(args, cmd, cwd=args.repo)
        if code != 0:
            return code

    config = _read_json(layout.checkpoint / "config.json", label="转换后 checkpoint config")
    manifest = {
        "format": "enactive-golden-path-v1",
        "profile": args.profile,
        "status": "setup",
        "source": {
            "repo_id": COSMOS3_REPO_ID,
            "url": COSMOS3_SOURCE_URL,
            "revision": revision,
            "license": COSMOS3_LICENSE_URL,
            "path": str(layout.source),
            "reused_local_snapshot": bool(args.source_dir),
        },
        "checkpoint": {
            "path": str(layout.checkpoint),
            "model_type": config.get("model_type"),
        },
        "task": {
            "input": "language prompt",
            "outputs": ["canonical 49-frame 720x480 enactive_demo.mp4"],
            "quality_claim": "deterministic checkpoint conversion and video-generation regression",
            "decoded_frames_sha256": COSMOS3_DECODED_FRAMES_SHA256,
        },
    }
    _write_json(layout.manifest, manifest)
    emit(
        args,
        manifest,
        "\n".join(
            [
                f"setup complete: {layout.workspace}",
                f"source: {layout.source}",
                f"enactive checkpoint: {layout.checkpoint}",
                f"next: enactive model golden-path run {args.profile} --workspace {layout.workspace}",
            ]
        ),
    )
    return 0


def _run_command(args, layout: GoldenPathLayout) -> list[str | Path]:
    command: list[str | Path] = [
        python_executable(args.repo),
        "-m",
        "enactive.modeling.models.layerwise.video_action_flow.video_generation",
        "--ckpt_dir",
        layout.checkpoint,
        "--output",
        layout.video,
        "--prompt_path",
        COSMOS3_PROMPT_PATH,
        "--prompt",
        COSMOS3_PROMPT,
        "--num_frames",
        str(COSMOS3_NUM_FRAMES),
        "--height",
        str(COSMOS3_HEIGHT),
        "--width",
        str(COSMOS3_WIDTH),
        "--steps",
        str(COSMOS3_STEPS),
        "--guidance_scale",
        str(COSMOS3_GUIDANCE_SCALE),
        "--fps",
        str(COSMOS3_FPS),
        "--seed",
        str(COSMOS3_SEED),
        "--dtype",
        COSMOS3_DTYPE,
        "--device",
        args.device,
    ]
    if args.offload_model_before_vae:
        command.append("--offload_model_before_vae")
    return command


def run_golden_path(args) -> int:
    _require_profile(args.profile)
    layout = _layout(args.workspace)
    prompt_path = Path(COSMOS3_PROMPT_PATH).expanduser()
    resolved_prompt_path = prompt_path if prompt_path.is_absolute() else args.repo / prompt_path
    if not resolved_prompt_path.is_file():
        raise CliError(f"Cosmos3 prompt recipe 不存在: {resolved_prompt_path}")
    if not layout.manifest.is_file() and not args.dry_run:
        raise CliError(
            f"Golden Path 尚未 setup: {layout.workspace}; "
            f"先运行 enactive model golden-path setup {args.profile} --workspace {layout.workspace}"
        )
    cmd = _run_command(args, layout)
    if args.dry_run:
        return run_process(args, cmd, cwd=args.repo)

    checkpoint_config = _read_json(layout.checkpoint / "config.json", label="checkpoint config")
    operators = normalize_operators(checkpoint_config.get("operators"))
    if operators.get("mot_attention") != COSMOS3_OPERATORS["mot_attention"]:
        raise CliError(
            "Cosmos3 Golden Path requires operators.mot_attention with "
            f"backend='torch_sdpa', got {checkpoint_config.get('operators')!r}"
        )

    if layout.results.exists() and not args.force:
        raise CliError(f"结果目录已存在: {layout.results}; 使用 --force 重新运行")
    if layout.results.exists():
        shutil.rmtree(layout.results)
    layout.results.mkdir(parents=True, exist_ok=True)

    run_manifest = {
        "format": "enactive-golden-path-run-v1",
        "profile": args.profile,
        "prompt": COSMOS3_PROMPT,
        "prompt_path": COSMOS3_PROMPT_PATH,
        "checkpoint": str(layout.checkpoint),
        "device": args.device,
        "dtype": COSMOS3_DTYPE,
        "model_contract": {
            "operators": {
                "mot_attention": operators["mot_attention"].to_dict(),
            }
        },
        "offload_model_before_vae": bool(args.offload_model_before_vae),
        "seed": COSMOS3_SEED,
        "video": {
            "path": str(layout.video),
            "num_frames": COSMOS3_NUM_FRAMES,
            "height": COSMOS3_HEIGHT,
            "width": COSMOS3_WIDTH,
            "fps": COSMOS3_FPS,
            "steps": COSMOS3_STEPS,
            "guidance_scale": COSMOS3_GUIDANCE_SCALE,
            "decoded_frames_sha256": COSMOS3_DECODED_FRAMES_SHA256,
        },
        "status": "running",
    }
    _write_json(layout.run_manifest, run_manifest)
    code = run_process(args, cmd, cwd=args.repo)
    run_manifest["status"] = "complete" if code == 0 else "failed"
    run_manifest["exit_code"] = int(code)
    _write_json(layout.run_manifest, run_manifest)
    if code != 0:
        return code
    return verify_golden_path(args, emit_result=True)


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _video_check(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, f"missing: {path}"
    try:
        import av

        with av.open(str(path)) as container:
            stream = next((stream for stream in container.streams if stream.type == "video"), None)
            if stream is None:
                return False, f"no video stream: {path}"
            digest = hashlib.sha256()
            count = 0
            width = 0
            height = 0
            for frame in container.decode(stream):
                if count == 0:
                    width = int(frame.width)
                    height = int(frame.height)
                digest.update(frame.to_ndarray(format="rgb24").tobytes())
                count += 1
            if count == 0:
                return False, f"no decodable frame: {path}"
            fps = float(stream.average_rate) if stream.average_rate is not None else 0.0
            decoded_sha256 = digest.hexdigest()
            ok = (
                count == COSMOS3_NUM_FRAMES
                and width == COSMOS3_WIDTH
                and height == COSMOS3_HEIGHT
                and fps == float(COSMOS3_FPS)
                and decoded_sha256 == COSMOS3_DECODED_FRAMES_SHA256
            )
            return (
                ok,
                f"codec={stream.codec_context.name} frames={count}/{COSMOS3_NUM_FRAMES} "
                f"size={width}x{height} fps={fps:g} decoded_sha256={decoded_sha256}",
            )
    except Exception as exc:
        return False, f"cannot decode {path}: {exc}"


def verify_golden_path(args, *, emit_result: bool = True) -> int:
    _require_profile(args.profile)
    layout = _layout(args.workspace)
    checks: list[dict[str, Any]] = []

    manifest = _read_json(layout.manifest, label="Golden Path manifest")
    checks.extend(
        [
            _check(
                "manifest_profile",
                manifest.get("profile") == args.profile,
                f"expected={args.profile} actual={manifest.get('profile')}",
            ),
            _check(
                "source_revision",
                (manifest.get("source") or {}).get("revision") == COSMOS3_REVISION,
                str((manifest.get("source") or {}).get("revision")),
            ),
            _check(
                "canonical_frame_fingerprint",
                (manifest.get("task") or {}).get("decoded_frames_sha256")
                == COSMOS3_DECODED_FRAMES_SHA256,
                str((manifest.get("task") or {}).get("decoded_frames_sha256")),
            ),
        ]
    )

    config = _read_json(layout.checkpoint / "config.json", label="checkpoint config")
    try:
        operators = normalize_operators(config.get("operators"))
    except ValueError:
        operators = {}
    checks.extend(
        [
            _check(
                "checkpoint_identity",
                checkpoint_model_family(config) == "layerwise"
                and config.get("generator_core") == "video_action_flow",
                f"type={config.get('model_type')}",
            ),
            _check(
                "checkpoint_mot_attention",
                operators.get("mot_attention") == COSMOS3_OPERATORS["mot_attention"],
                str(config.get("operators")),
            ),
            _check("checkpoint_vae", bool(config.get("vae_config")), "self-contained vae_config"),
            _check(
                "checkpoint_weights",
                (layout.checkpoint / "model.safetensors").is_file()
                or (layout.checkpoint / "model.safetensors.index.json").is_file(),
                str(layout.checkpoint),
            ),
        ]
    )

    run_manifest = _read_json(layout.run_manifest, label="run manifest")
    checks.append(_check("run_status", run_manifest.get("status") == "complete", str(run_manifest.get("status"))))
    run_model_contract = run_manifest.get("model_contract") or {}
    recorded_operators = run_model_contract.get("operators") or {}
    try:
        recorded_mot_attention = normalize_operators(
            {"mot_attention": recorded_operators["mot_attention"]}
        ).get("mot_attention")
    except (KeyError, ValueError):
        recorded_mot_attention = None
    checks.append(
        _check(
            "run_mot_attention",
            recorded_mot_attention == COSMOS3_OPERATORS["mot_attention"],
            str(recorded_mot_attention),
        )
    )
    recorded_prompt_path = Path(str(run_manifest.get("prompt_path", ""))).expanduser()
    resolved_prompt_path = (
        recorded_prompt_path if recorded_prompt_path.is_absolute() else args.repo / recorded_prompt_path
    )
    checks.append(
        _check(
            "prompt_recipe",
            resolved_prompt_path.is_file()
            and resolved_prompt_path.resolve() == (args.repo / COSMOS3_PROMPT_PATH).resolve(),
            str(resolved_prompt_path),
        )
    )
    video_manifest = run_manifest.get("video") or {}
    expected_parameters = {
        "num_frames": COSMOS3_NUM_FRAMES,
        "height": COSMOS3_HEIGHT,
        "width": COSMOS3_WIDTH,
        "fps": COSMOS3_FPS,
        "steps": COSMOS3_STEPS,
        "guidance_scale": COSMOS3_GUIDANCE_SCALE,
        "decoded_frames_sha256": COSMOS3_DECODED_FRAMES_SHA256,
    }
    checks.extend(
        [
            _check(
                "canonical_prompt",
                run_manifest.get("prompt") == COSMOS3_PROMPT,
                str(run_manifest.get("prompt")),
            ),
            _check(
                "canonical_sampling",
                run_manifest.get("dtype") == COSMOS3_DTYPE
                and run_manifest.get("seed") == COSMOS3_SEED
                and all(video_manifest.get(key) == value for key, value in expected_parameters.items()),
                json.dumps(
                    {
                        "dtype": run_manifest.get("dtype"),
                        "seed": run_manifest.get("seed"),
                        **{key: video_manifest.get(key) for key in expected_parameters},
                    },
                    sort_keys=True,
                ),
            ),
        ]
    )
    video_ok, video_detail = _video_check(layout.video)
    checks.append(
        _check(
            "canonical_video",
            video_ok,
            video_detail,
        )
    )

    payload = {
        "profile": args.profile,
        "workspace": layout.workspace,
        "ok": all(check["ok"] for check in checks),
        "checks": checks,
        "artifacts": {"video": layout.video, "run": layout.run_manifest},
    }
    rows = [(check["name"], "ok" if check["ok"] else "FAIL", check["detail"]) for check in checks]
    text = table(("check", "status", "detail"), rows)
    if emit_result:
        emit(args, payload, text)
    return 0 if payload["ok"] else 1


__all__ = [
    "COSMOS3_PROFILE",
    "COSMOS3_REVISION",
    "COSMOS3_NUM_FRAMES",
    "COSMOS3_OPERATORS",
    "COSMOS3_PROMPT_PATH",
    "list_golden_paths",
    "run_golden_path",
    "setup_golden_path",
    "verify_golden_path",
]
