"""Layer-wise intermediate dump for DreamZero generator inference.

Hooks the entry-side intermediates that are easy to capture without changing
the WAN execution path under test: ``prompt_embs`` (text encoder output),
``clip_feas`` + ``ys`` (image encoder + initial VAE), and the two seeded
noises ``noise_obs`` + ``noise_action`` (RNG output that drives the entire
flow-matching sample loop). Then for each diffusion step we also dump
``noisy_input``, ``model_output`` and ``prev_sample`` so we can find which
step first diverges between enactive-native and the open-source reference.

This is the dump-only side. The diff-only side is
``tools/dreamzero/diff_intermediate_dump.py``.

Usage::

    # Open-source reference
    ${DREAMZERO_VENV}/bin/python -u tools/dreamzero/dump_layer_intermediates.py \\
        --variant ref --model-path "${DREAMZERO_MODELS}/DreamZero-DROID" \\
        --out-dir outputs/dreamzero_compare/scratch/ref_intermediates

    # enactive-native
    uv run python -u tools/dreamzero/dump_layer_intermediates.py \\
        --variant enactive --model-path "${DREAMZERO_MODELS}/DreamZero-DROID" \\
        --ref-inputs outputs/dreamzero_compare/scratch/reference/normalized_input.npz \\
        --ref-text-inputs outputs/dreamzero_compare/scratch/reference/normalized_input_text.json \\
        --out-dir outputs/dreamzero_compare/scratch/enactive_intermediates

Both runs target the same checkpoint, same seed, same normalized inputs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=("ref", "enactive"))
    p.add_argument("--model-path", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ref-inputs", help="(enactive only) path to reference normalized_input.npz")
    p.add_argument("--ref-text-inputs", help="(enactive only) reference normalized_input_text.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt", default="pick up the cube and place it on the plate")
    p.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    return p.parse_args()


def _resolve_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[name]


# ---------------------------------------------------------------------------
# Shared hook infra: we monkey-patch the generator methods on whichever
# class object the variant ends up using, capturing inputs / outputs into a
# global ``captured`` dict. Step-wise data is keyed by index.
# ---------------------------------------------------------------------------


def install_hooks(GeneratorClass, scheduler_module, captured: dict) -> None:
    orig_encode_prompt = GeneratorClass.encode_prompt
    orig_encode_image = GeneratorClass.encode_image
    orig_generate_noise = GeneratorClass.generate_noise

    def hooked_encode_prompt(self, input_ids, attention_mask):
        out = orig_encode_prompt(self, input_ids, attention_mask)
        idx = captured.setdefault("encode_prompt_calls", [])
        idx.append({
            "input_ids": input_ids.detach().to(dtype=torch.int64).cpu().numpy(),
            "attention_mask": attention_mask.detach().to(dtype=torch.int64).cpu().numpy(),
            "prompt_emb": out.detach().to(dtype=torch.float32).cpu().numpy(),
        })
        return out

    def hooked_encode_image(self, image, num_frames, height, width):
        clip_feas, ys, image_out = orig_encode_image(self, image, num_frames, height, width)
        captured["encode_image"] = {
            "image_input": image.detach().to(dtype=torch.float32).cpu().numpy(),
            "clip_feas": clip_feas.detach().to(dtype=torch.float32).cpu().numpy(),
            "ys": ys.detach().to(dtype=torch.float32).cpu().numpy(),
            "image_out": image_out.detach().to(dtype=torch.float32).cpu().numpy(),
        }
        return clip_feas, ys, image_out

    noise_calls: list = []
    def hooked_generate_noise(self, shape, seed, device, dtype):
        out = orig_generate_noise(self, shape, seed=seed, device=device, dtype=dtype)
        noise_calls.append({
            "shape": list(shape),
            "seed": int(seed) if hasattr(seed, "__int__") else seed,
            "dtype": str(dtype),
            "noise": out.detach().to(dtype=torch.float32).cpu().numpy(),
        })
        return out
    captured["generate_noise_calls"] = noise_calls

    GeneratorClass.encode_prompt = hooked_encode_prompt
    GeneratorClass.encode_image = hooked_encode_image
    GeneratorClass.generate_noise = hooked_generate_noise

    # FlowUniPCMultistepScheduler.step intercepts per-diffusion-step transition.
    if scheduler_module is not None:
        Sched = scheduler_module.FlowUniPCMultistepScheduler
        orig_step = Sched.step
        step_calls: list = []
        captured["scheduler_step_calls"] = step_calls

        def hooked_step(self, model_output, timestep, sample, return_dict=False, **kwargs):
            res = orig_step(self, model_output, timestep, sample, return_dict=return_dict, **kwargs)
            prev_sample = res[0] if isinstance(res, tuple) else (res.prev_sample if hasattr(res, "prev_sample") else res)
            step_calls.append({
                "step_idx": len(step_calls),
                "timestep": int(timestep) if hasattr(timestep, "__int__") else float(timestep),
                "model_output": model_output.detach().to(dtype=torch.float32).cpu().numpy(),
                "sample_in": sample.detach().to(dtype=torch.float32).cpu().numpy(),
                "prev_sample": prev_sample.detach().to(dtype=torch.float32).cpu().numpy(),
            })
            return res

        Sched.step = hooked_step


def save_captured(out_dir: Path, captured: dict, final_action: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "final_normalized_action.npy", final_action)

    # encode_prompt: there may be multiple (positive + negative)
    for i, call in enumerate(captured.get("encode_prompt_calls", [])):
        np.savez(out_dir / f"encode_prompt_{i:02d}.npz", **call)

    if "encode_image" in captured:
        np.savez(out_dir / "encode_image.npz", **captured["encode_image"])

    for i, call in enumerate(captured.get("generate_noise_calls", [])):
        np.savez(
            out_dir / f"generate_noise_{i:02d}.npz",
            shape=np.array(call["shape"], dtype=np.int64),
            seed=np.int64(call.get("seed", -1)) if isinstance(call.get("seed"), int) else np.int64(-1),
            noise=call["noise"],
        )

    for call in captured.get("scheduler_step_calls", []):
        np.savez(
            out_dir / f"scheduler_step_{call['step_idx']:02d}.npz",
            step_idx=np.int64(call["step_idx"]),
            timestep=np.float64(call["timestep"]),
            model_output=call["model_output"],
            sample_in=call["sample_in"],
            prev_sample=call["prev_sample"],
        )

    manifest = {
        "encode_prompt_count": len(captured.get("encode_prompt_calls", [])),
        "encode_image": "encode_image" in captured,
        "generate_noise_count": len(captured.get("generate_noise_calls", [])),
        "scheduler_step_count": len(captured.get("scheduler_step_calls", [])),
        "final_action_shape": list(final_action.shape),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[dump] manifest: {manifest}", flush=True)
    print(f"[dump] → {out_dir}", flush=True)


# ---------------------------------------------------------------------------
# Variant ref: open-source dreamzero, runs through GrootSimPolicy (same path
# as run_reference_inference.py) but with intermediates hooked.
# ---------------------------------------------------------------------------


def main_ref(args: argparse.Namespace, captured: dict) -> int:
    os.environ.setdefault("ENABLE_DIT_CACHE", "true")
    os.environ.setdefault("ATTENTION_BACKEND", "TE")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    torch._dynamo.config.recompile_limit = 800

    # Mirror the offline-bundle patches from run_reference_inference.py.
    bundle_root = os.environ.get("DREAMZERO_MODELS")
    if bundle_root:
        wan21_dir = os.path.join(bundle_root, "Wan2.1-I2V-14B-480P")
        from groot.vla.model.dreamzero.generator import wan_flow_matching_action_tf as wfm

        def _local_hf_download(filename, repo_id=wfm.WAN_HF_REPO_ID):
            candidate = os.path.join(wan21_dir, filename)
            if os.path.exists(candidate):
                return candidate
            raise FileNotFoundError(filename)
        wfm.hf_download = _local_hf_download

        def _local_hf_hub_download(*a, **k):
            filename = k.get("filename") or (a[1] if len(a) > 1 else None)
            candidate = os.path.join(wan21_dir, filename)
            if os.path.exists(candidate):
                return candidate
            raise FileNotFoundError(filename)
        wfm.hf_hub_download = _local_hf_hub_download

        import transformers as _hf_tx
        redirects = {
            "google/umt5-xxl": os.path.join(wan21_dir, "google", "umt5-xxl"),
            "xlm-roberta-large": os.path.join(wan21_dir, "xlm-roberta-large"),
        }
        for cls_name in ("AutoTokenizer", "AutoProcessor"):
            cls = getattr(_hf_tx, cls_name, None)
            if cls is None:
                continue
            orig = cls.from_pretrained
            def _wrap(name, *a, _orig=orig, **kw):
                return _orig(redirects.get(str(name), name), *a, **kw)
            cls.from_pretrained = classmethod(lambda cls, n, *a, _w=_wrap, **kw: _w(n, *a, **kw))

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from groot.vla.data.schema import EmbodimentTag
    from groot.vla.model.n1_5.sim_policy import GrootSimPolicy
    from groot.vla.model.dreamzero.generator.wan_flow_matching_action_tf import WANPolicyHead
    from groot.vla.model.dreamzero.modules import flow_unipc_multistep_scheduler as sched_mod
    from tianshou.data import Batch

    install_hooks(WANPolicyHead, sched_mod, captured)

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    mesh = init_device_mesh(device_type="cuda", mesh_shape=(world_size,), mesh_dim_names=("ip",))

    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag("oxe_droid"),
        model_path=args.model_path,
        device=f"cuda:{rank}",
        device_mesh=mesh,
    )

    # Use the same synthetic obs the reference inference uses.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_reference_inference import make_synthetic_obs, extract_action  # noqa: E402
    obs = make_synthetic_obs(seed=args.seed, prompt=args.prompt, num_frames=1)

    batch = Batch(obs=obs)
    dist.barrier()
    with torch.no_grad():
        result_batch, video_pred = policy.lazy_joint_forward_causal(batch)
    dist.barrier()

    if rank != 0:
        return 0

    final = extract_action(result_batch)
    save_captured(Path(args.out_dir), captured, final)
    return 0


# ---------------------------------------------------------------------------
    # Variant enactive: enactive-native model, fed normalized_input dumped by the ref run
    # (so we eliminate transform-side divergence and isolate model code).
# ---------------------------------------------------------------------------


def main_enactive(args: argparse.Namespace, captured: dict) -> int:
    if not args.ref_inputs:
        raise SystemExit("--ref-inputs is required for variant enactive")

    torch._dynamo.config.recompile_limit = 800
    os.environ.setdefault("GENERATOR_MODELS", os.environ.get("DREAMZERO_MODELS", str(Path(args.model_path).parent)))
    os.environ.setdefault("GENERATOR_DISABLE_COMPILE", os.environ.get("DREAMZERO_DISABLE_COMPILE", "0"))

    from enactive.modeling.models.generator import GeneratorModel
    from enactive.modeling.models.generator.causal_video_action_generator import CausalVideoActionGenerator
    from enactive.modeling.models.generator import flow_unipc_multistep_scheduler as sched_mod

    install_hooks(CausalVideoActionGenerator, sched_mod, captured)

    print("[enactive] loading model...", flush=True)
    model = GeneratorModel.from_pretrained(args.model_path)
    model.to(device="cuda", dtype=_resolve_dtype(args.dtype))
    if hasattr(model, "post_initialize"):
        model.post_initialize()

    ref_np = dict(np.load(args.ref_inputs, allow_pickle=False))
    ref_text_path = Path(args.ref_text_inputs) if args.ref_text_inputs else None
    ref_text: dict = {}
    if ref_text_path and ref_text_path.exists():
        ref_text = json.loads(ref_text_path.read_text(encoding="utf-8"))

    head_dtype = next(model.generator.parameters()).dtype
    device = torch.device("cuda")
    norm_input: dict[str, Any] = {}
    for k, v in ref_np.items():
        t = torch.from_numpy(v).to(device)
        if torch.is_floating_point(t):
            t = t.to(dtype=head_dtype)
        norm_input[k] = t
    norm_input.update(ref_text)

    print("[enactive] running lazy_joint_video_action...", flush=True)
    with torch.inference_mode():
        out = model.lazy_joint_video_action(norm_input)
    final = out["action_pred"].detach().to(dtype=torch.float32).cpu().numpy()
    save_captured(Path(args.out_dir), captured, final)
    return 0


def main() -> int:
    args = parse_args()
    captured: dict = {}
    if args.variant == "ref":
        return main_ref(args, captured)
    return main_enactive(args, captured)


if __name__ == "__main__":
    sys.exit(main())
