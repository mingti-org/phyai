"""Open-source DreamZero ground-truth inference (single-GPU, torchrun standalone).

enactive-native DreamZero 复刻完成后，需要一份"开源参考实现在同输入下的输出"作 max-abs < 1e-3
对齐 baseline。这个脚本提供该 baseline。它住在 ``tools/dreamzero/`` 因为：

- 它依赖开源 ``groot.*``，必须在 ``$DREAMZERO_VENV`` 里跑（Enactive uv env 永远不 import groot）；
- 它属于"装配 / 转换 / 数值对齐"工具，按 openpi tools/ 模板放在 tools 下。

启动方式（必须 torchrun，因为 GrootSimPolicy 内部依赖 dist.get_rank）::

    cd "$ENACTIVE_REPO"
    "$DREAMZERO_VENV/bin/python" -m torch.distributed.run --standalone --nproc_per_node=1 \
        tools/dreamzero/run_reference_inference.py \
            --model-path "$DREAMZERO_MODELS/DreamZero-DROID" \
            --out-dir outputs/dreamzero_compare/scratch/reference \
            --seed 0

输出落到 ``--out-dir``::

    inputs.npz          # 合成观察 (3 view video + state + prompt)
    action_pred.npy     # (FRAMES_PER_CHUNK, action_dim) ground truth
    video_pred.pt       # 内部 latent，留作后续逐层比对
    manifest.json       # seed/dtype/shape/checkpoint metadata

之后 enactive-native 用同一份 inputs.npz 跑一遍，diff `action_pred.npy` 即可量化对齐误差。
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy
from tianshou.data import Batch


IMAGE_RESOLUTION_HW = (180, 320)
DROID_VIEWS = ("video.exterior_image_1_left", "video.exterior_image_2_left", "video.wrist_image_left")
DEFAULT_PROMPT = "pick up the cube and place it on the plate"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Open-source DreamZero ground-truth single-GPU inference")
    p.add_argument("--model-path", required=True, help="DreamZero-DROID checkpoint dir")
    p.add_argument("--out-dir", required=True, help="output dir for inputs.npz / action_pred.npy / manifest.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--enable-dit-cache", action="store_true", default=True)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    return p.parse_args()


def init_mesh():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    mesh = init_device_mesh(device_type="cuda", mesh_shape=(world_size,), mesh_dim_names=("ip",))
    return mesh, rank


def patch_hf_download_to_local_bundle() -> None:
    """Make groot's ``hf_download`` resolve from a local Wan2.1 bundle.

    DreamZero's ``ensure_file(path, filename, repo_id)`` first tries the explicit
    path, then falls back to ``hf_download(filename, repo_id)`` which calls
    ``hf_hub_download``. When ``path`` is None (DreamZero-DROID checkpoint case)
    and we're offline / behind GFW, that call fails. We swap the fallback to a
    local lookup under ``$DREAMZERO_MODELS/Wan2.1-I2V-14B-480P/`` so the
    reference run uses the same files our enactive-native loader does.
    """

    from groot.vla.model.dreamzero.generator import wan_flow_matching_action_tf as wfm
    bundle_root = os.environ.get("DREAMZERO_MODELS")
    if not bundle_root:
        return
    wan21_dir = os.path.join(bundle_root, "Wan2.1-I2V-14B-480P")
    if not os.path.isdir(wan21_dir):
        return

    def _local_hf_download(filename, repo_id=wfm.WAN_HF_REPO_ID):
        candidate = os.path.join(wan21_dir, filename)
        if os.path.exists(candidate):
            return candidate
        candidate2 = os.path.join(wan21_dir, os.path.basename(filename))
        if os.path.exists(candidate2):
            return candidate2
        raise FileNotFoundError(
            f"Local Wan2.1 bundle missing required file: {filename} under {wan21_dir}"
        )

    wfm.hf_download = _local_hf_download

    # WANPolicyHead.__init__ also directly calls ``hf_hub_download(repo_id=..., filename=...)``
    # for the DiT shard index + shards (L269/L274 in wan_flow_matching_action_tf.py)
    # when diffusion_model_pretrained_path is None. Monkey-patch
    # ``hf_hub_download`` in the same module namespace so those calls go local.
    def _local_hf_hub_download(*args, **kwargs):
        filename = kwargs.get("filename") or (args[1] if len(args) > 1 else None)
        repo_id = kwargs.get("repo_id") or (args[0] if len(args) > 0 else None)
        if filename is None:
            raise ValueError(f"hf_hub_download patch: missing filename (args={args}, kwargs={kwargs})")
        candidate = os.path.join(wan21_dir, filename)
        if os.path.exists(candidate):
            return candidate
        raise FileNotFoundError(
            f"Local Wan2.1 bundle missing required file: {filename} (repo={repo_id}, dir={wan21_dir})"
        )

    wfm.hf_hub_download = _local_hf_hub_download
    print(f"[ref] patched hf_download + hf_hub_download → local bundle {wan21_dir}", flush=True)

    # transformers.AutoTokenizer.from_pretrained("google/umt5-xxl") goes to
    # huggingface.co by default; redirect well-known names to local subdirs of
    # the Wan2.1 bundle (the bundle has google/umt5-xxl/ and xlm-roberta-large/).
    import transformers as _hf_tx
    _TOKENIZER_REDIRECTS = {
        "google/umt5-xxl": os.path.join(wan21_dir, "google", "umt5-xxl"),
        "xlm-roberta-large": os.path.join(wan21_dir, "xlm-roberta-large"),
    }
    _origs = {}
    for cls_name in ("AutoTokenizer", "AutoProcessor"):
        cls = getattr(_hf_tx, cls_name, None)
        if cls is None:
            continue
        orig = cls.from_pretrained
        _origs[cls_name] = orig
        def _wrap(name_or_path, *args, _orig=orig, **kwargs):
            target = _TOKENIZER_REDIRECTS.get(str(name_or_path), name_or_path)
            return _orig(target, *args, **kwargs)
        cls.from_pretrained = classmethod(lambda cls, name, *a, _w=_wrap, **kw: _w(name, *a, **kw))
    print(f"[ref] patched AutoTokenizer/AutoProcessor for: {sorted(_TOKENIZER_REDIRECTS)}", flush=True)


def make_synthetic_obs(*, seed: int, prompt: str, num_frames: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    h, w = IMAGE_RESOLUTION_HW
    obs: dict[str, np.ndarray | str] = {}
    for view in DROID_VIEWS:
        obs[view] = rng.integers(0, 256, size=(num_frames, h, w, 3), dtype=np.uint8)
    obs["state.joint_position"] = rng.standard_normal(size=(1, 7)).astype(np.float64)
    obs["state.gripper_position"] = rng.standard_normal(size=(1, 1)).astype(np.float64)
    obs["annotation.language.action_text"] = prompt
    return obs


def dump_inputs(out_dir: Path, obs: dict) -> None:
    np_payload = {k: v for k, v in obs.items() if isinstance(v, np.ndarray)}
    np.savez(out_dir / "inputs.npz", **np_payload)
    text_payload = {k: v for k, v in obs.items() if isinstance(v, str)}
    (out_dir / "inputs_text.json").write_text(json.dumps(text_payload, indent=2), encoding="utf-8")


def extract_action(result_batch) -> np.ndarray:
    """``result_batch.act`` is a tianshou Batch with ``action.*`` keys."""
    act = result_batch.act
    joint = None
    gripper = None
    for k in dir(act):
        if not k.startswith("action."):
            continue
        v = getattr(act, k)
        if isinstance(v, torch.Tensor):
            v = v.detach().to(dtype=torch.float32).cpu().numpy()
        if "joint_position" in k:
            joint = v
        elif "gripper" in k:
            gripper = v
    if joint is None:
        raise RuntimeError("DreamZero result_batch.act has no action.joint_position key")
    if joint.ndim == 1:
        joint = joint.reshape(1, -1)
    if gripper is None:
        gripper = np.zeros((joint.shape[0], 1), dtype=np.float32)
    elif gripper.ndim == 0:
        gripper = gripper.reshape(1, 1)
    elif gripper.ndim == 1:
        gripper = gripper.reshape(-1, 1)
    return np.concatenate([joint, gripper], axis=-1).astype(np.float32)


def main() -> int:
    args = parse_args()
    os.environ.setdefault("ENABLE_DIT_CACHE", "true" if args.enable_dit_cache else "false")
    os.environ.setdefault("ATTENTION_BACKEND", "TE")
    torch._dynamo.config.recompile_limit = 800

    mesh, rank = init_mesh()
    device = f"cuda:{rank}"

    # Redirect groot's ``hf_download`` to the local Wan2.1 bundle so the
    # reference run never tries to hit huggingface.co (which would fail
    # offline / behind GFW).
    patch_hf_download_to_local_bundle()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if rank == 0:
        print(f"[ground-truth] model_path: {args.model_path}", flush=True)
        print(f"[ground-truth] out_dir   : {out_dir}", flush=True)

    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag("oxe_droid"),
        model_path=args.model_path,
        device=device,
        device_mesh=mesh,
    )

    obs = make_synthetic_obs(seed=args.seed, prompt=args.prompt, num_frames=1)
    if rank == 0:
        dump_inputs(out_dir, obs)

    batch = Batch(obs=obs)

    # Intercept the internal "normalized_input" + "normalized_action" handed to
    # ``lazy_joint_video_action_causal`` so enactive-native parity tests can
    # bypass the GrootSimPolicy transform/unapply layers (which depend on
    # private dataset config) and compare model outputs directly.
    captured = {}
    if rank == 0:
        orig_method = policy.trained_model.lazy_joint_video_action_causal
        def _wrapped(normalized_input, **kwargs):
            captured["normalized_input"] = {
                k: (v.detach().cpu() if torch.is_tensor(v) else v)
                for k, v in normalized_input.items()
            }
            out = orig_method(normalized_input, **kwargs)
            captured["normalized_action"] = out["action_pred"].detach().to(dtype=torch.float32).cpu()
            captured["video_pred"] = out["video_pred"]
            return out
        policy.trained_model.lazy_joint_video_action_causal = _wrapped

    dist.barrier()
    with torch.no_grad():
        result_batch, video_pred = policy.lazy_joint_forward_causal(batch)
    dist.barrier()

    if rank != 0:
        return 0

    action = extract_action(result_batch)
    np.save(out_dir / "action_pred.npy", action)
    if isinstance(video_pred, torch.Tensor):
        torch.save(video_pred.detach().cpu(), out_dir / "video_pred.pt")
    elif video_pred is not None:
        torch.save(video_pred, out_dir / "video_pred.pt")

    # Dump the bypass-friendly tensors captured before unapply (policy-head
    # comparison surface for enactive-native parity testing).
    if "normalized_action" in captured:
        np.save(
            out_dir / "normalized_action.npy",
            captured["normalized_action"].numpy().astype(np.float32),
        )
    if "normalized_input" in captured:
        np_payload = {k: v.numpy() if hasattr(v, "numpy") else v for k, v in captured["normalized_input"].items() if hasattr(v, "numpy")}
        if np_payload:
            np.savez(out_dir / "normalized_input.npz", **np_payload)
        str_payload = {k: v for k, v in captured["normalized_input"].items() if isinstance(v, str)}
        if str_payload:
            (out_dir / "normalized_input_text.json").write_text(
                json.dumps(str_payload, indent=2), encoding="utf-8",
            )

    manifest = {
        "model_path": args.model_path,
        "seed": int(args.seed),
        "prompt": args.prompt,
        "image_resolution_hw": list(IMAGE_RESOLUTION_HW),
        "action_pred_shape": list(action.shape),
        "action_pred_dtype": str(action.dtype),
        "normalized_action_shape": list(captured.get("normalized_action").shape) if "normalized_action" in captured else None,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "torch_version": torch.__version__,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[ground-truth] action_pred shape={action.shape} dtype={action.dtype}", flush=True)
    if "normalized_action" in captured:
        print(f"[ground-truth] normalized_action shape={captured['normalized_action'].shape}", flush=True)
    print(f"[ground-truth] dumped to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
