"""
分析 Pi 训练 loss 曲线（action_loss / grad_norm / lr schedule）。
运行: cd <repo> && uv run python tools/training_eval_diagnostics/analyze_pi_loss.py --output_dir <training_output_dir>
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

def parse_args():
    p = argparse.ArgumentParser(description="Pi model training loss analysis")
    p.add_argument(
        "--output_dir",
        required=True,
        help="Training output directory containing trainer_state.json.",
    )
    p.add_argument(
        "--save_dir",
        default=None,
        help="Directory to save plots and results. Defaults to output_dir/analysis/.",
    )
    p.add_argument(
        "--ma_window",
        type=int,
        default=50,
        help="Moving average window size (default: 50).",
    )
    p.add_argument(
        "--trend_window",
        type=int,
        default=500,
        help="Number of recent steps for trend analysis (default: 500).",
    )
    p.add_argument(
        "--spike_threshold",
        type=float,
        default=3.0,
        help="Spike detection threshold: multiples of moving average (default: 3.0).",
    )
    return p.parse_args()


def load_trainer_state(output_dir: str) -> dict | None:
    """Load trainer_state.json from the output directory."""
    state_path = Path(output_dir) / "trainer_state.json"
    if not state_path.exists():
        # Also check checkpoints for trainer_state
        ckpts = sorted(
            [d for d in Path(output_dir).iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
            key=lambda d: int(d.name.split("-")[-1]),
        )
        if ckpts:
            alt_path = ckpts[-1] / "trainer_state.json"
            if alt_path.exists():
                print(f"[info] Using trainer_state from latest checkpoint: {alt_path}")
                state_path = alt_path
            else:
                return None
        else:
            return None

    with open(state_path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_metrics(trainer_state: dict) -> dict:
    """Extract step-wise metrics from trainer_state log_history."""
    log_history = trainer_state.get("log_history", [])
    if not log_history:
        return {}

    steps = []
    action_losses = []
    total_losses = []
    grad_norms = []
    learning_rates = []

    for entry in log_history:
        step = entry.get("step")
        if step is None:
            continue

        # Look for various loss key names
        action_loss = entry.get("loss_action") or entry.get("action_loss") or entry.get("loss")
        total_loss = entry.get("loss")
        grad_norm = entry.get("grad_norm")
        lr = entry.get("learning_rate")

        if action_loss is not None:
            steps.append(step)
            action_losses.append(float(action_loss))
            total_losses.append(float(total_loss) if total_loss is not None else float(action_loss))
            grad_norms.append(float(grad_norm) if grad_norm is not None else None)
            learning_rates.append(float(lr) if lr is not None else None)

    return {
        "steps": np.array(steps),
        "action_loss": np.array(action_losses),
        "total_loss": np.array(total_losses),
        "grad_norm": np.array([g if g is not None else np.nan for g in grad_norms]),
        "learning_rate": np.array([lr if lr is not None else np.nan for lr in learning_rates]),
    }


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Compute moving average, padding the beginning with the first available value."""
    if len(values) < window:
        return np.full_like(values, values.mean())
    kernel = np.ones(window) / window
    ma = np.convolve(values, kernel, mode="valid")
    # Pad the beginning
    pad = np.full(window - 1, ma[0])
    return np.concatenate([pad, ma])


def detect_spikes(values: np.ndarray, ma: np.ndarray, threshold: float) -> list[dict]:
    """Detect loss spikes where value > threshold * moving_average."""
    spikes = []
    for i in range(len(values)):
        if ma[i] > 0 and values[i] > threshold * ma[i]:
            spikes.append({
                "index": int(i),
                "value": float(values[i]),
                "ma_value": float(ma[i]),
                "ratio": float(values[i] / ma[i]),
            })
    return spikes


def linear_trend(steps: np.ndarray, values: np.ndarray) -> dict:
    """Compute linear regression on the given data to detect trend."""
    if len(steps) < 2:
        return {"slope": 0.0, "r_squared": 0.0, "decreasing": False}

    # Remove NaN
    mask = ~np.isnan(values)
    s = steps[mask].astype(float)
    v = values[mask]
    if len(s) < 2:
        return {"slope": 0.0, "r_squared": 0.0, "decreasing": False}

    coeffs = np.polyfit(s, v, 1)
    slope = coeffs[0]

    # R-squared
    v_pred = np.polyval(coeffs, s)
    ss_res = np.sum((v - v_pred) ** 2)
    ss_tot = np.sum((v - v.mean()) ** 2)
    r_squared = 1.0 - ss_res / max(ss_tot, 1e-12)

    return {
        "slope": float(slope),
        "r_squared": float(r_squared),
        "decreasing": bool(slope < 0),
    }


def create_plots(metrics: dict, save_dir: str, ma_window: int):
    """Create and save matplotlib plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    steps = metrics["steps"]
    os.makedirs(save_dir, exist_ok=True)

    # Plot 1: Action Loss
    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
    ax.plot(steps, metrics["action_loss"], alpha=0.3, color="blue", linewidth=0.5, label="action_loss (raw)")
    ma = moving_average(metrics["action_loss"], ma_window)
    ax.plot(steps, ma, color="blue", linewidth=1.5, label=f"action_loss (MA-{ma_window})")
    ax.set_xlabel("Step")
    ax.set_ylabel("Action Loss")
    ax.set_title("Action Loss over Training Steps")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(save_dir, "action_loss.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")

    # Plot 2: Grad Norm
    grad_norm = metrics["grad_norm"]
    valid_mask = ~np.isnan(grad_norm)
    if valid_mask.any():
        fig, ax = plt.subplots(1, 1, figsize=(12, 5))
        ax.plot(steps[valid_mask], grad_norm[valid_mask], alpha=0.3, color="red", linewidth=0.5, label="grad_norm (raw)")
        gn_ma = moving_average(grad_norm[valid_mask], ma_window)
        ax.plot(steps[valid_mask], gn_ma, color="red", linewidth=1.5, label=f"grad_norm (MA-{ma_window})")
        ax.set_xlabel("Step")
        ax.set_ylabel("Gradient Norm")
        ax.set_title("Gradient Norm over Training Steps")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = os.path.join(save_dir, "grad_norm.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved: {path}")
    else:
        print("  [skip] No grad_norm data available for plotting.")

    # Plot 3: Learning Rate
    lr = metrics["learning_rate"]
    lr_valid = ~np.isnan(lr)
    if lr_valid.any():
        fig, ax = plt.subplots(1, 1, figsize=(12, 5))
        ax.plot(steps[lr_valid], lr[lr_valid], color="green", linewidth=1.5)
        ax.set_xlabel("Step")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate Schedule")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = os.path.join(save_dir, "learning_rate.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved: {path}")
    else:
        print("  [skip] No learning_rate data available for plotting.")

    # Combined plot
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    # Action loss
    axes[0].plot(steps, metrics["action_loss"], alpha=0.3, color="blue", linewidth=0.5)
    axes[0].plot(steps, moving_average(metrics["action_loss"], ma_window), color="blue", linewidth=1.5)
    axes[0].set_ylabel("Action Loss")
    axes[0].set_title("Pi Training Dashboard")
    axes[0].grid(True, alpha=0.3)

    # Grad norm
    if valid_mask.any():
        axes[1].plot(steps[valid_mask], grad_norm[valid_mask], alpha=0.3, color="red", linewidth=0.5)
        axes[1].plot(steps[valid_mask], moving_average(grad_norm[valid_mask], ma_window), color="red", linewidth=1.5)
    axes[1].set_ylabel("Gradient Norm")
    axes[1].grid(True, alpha=0.3)

    # LR
    if lr_valid.any():
        axes[2].plot(steps[lr_valid], lr[lr_valid], color="green", linewidth=1.5)
    axes[2].set_ylabel("Learning Rate")
    axes[2].set_xlabel("Step")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(save_dir, "pi_training_dashboard.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def print_summary(metrics: dict, ma_window: int, trend_window: int, spike_threshold: float, spikes: list):
    """Print analysis summary to stdout."""
    steps = metrics["steps"]
    action_loss = metrics["action_loss"]
    ma = moving_average(action_loss, ma_window)

    print("\n" + "=" * 80)
    print("Pi Training Loss Analysis Summary")
    print("=" * 80)

    print(f"\n  Total logged steps: {len(steps)}")
    if len(steps) > 0:
        print(f"  Step range: {int(steps[0])} - {int(steps[-1])}")
        print(f"  Current action_loss: {action_loss[-1]:.6f}")
        print(f"  Current MA-{ma_window} action_loss: {ma[-1]:.6f}")
        print(f"  Min action_loss: {action_loss.min():.6f} (at step {int(steps[action_loss.argmin()])})")
        print(f"  Max action_loss: {action_loss.max():.6f} (at step {int(steps[action_loss.argmax()])})")

    # Trend analysis on recent steps
    n_trend = min(trend_window, len(steps))
    if n_trend >= 10:
        trend = linear_trend(steps[-n_trend:], action_loss[-n_trend:])
        direction = "DECREASING" if trend["decreasing"] else "NOT DECREASING"
        print(f"\n  Trend (last {n_trend} steps):")
        print(f"    Direction: {direction}")
        print(f"    Slope: {trend['slope']:.2e} per step")
        print(f"    R-squared: {trend['r_squared']:.4f}")
        if not trend["decreasing"]:
            print("    --> WARNING: Loss is not decreasing in recent steps!")
        elif trend["r_squared"] > 0.5:
            print("    --> Loss is clearly decreasing with good fit.")
        else:
            print("    --> Loss trend is noisy but overall decreasing.")

    # Spike detection
    print(f"\n  Spike detection (threshold: {spike_threshold}x MA):")
    if spikes:
        print(f"    Found {len(spikes)} spike(s):")
        for spike in spikes[:10]:
            idx = spike["index"]
            print(f"      Step {int(steps[idx])}: loss={spike['value']:.4f}, MA={spike['ma_value']:.4f}, ratio={spike['ratio']:.2f}x")
        if len(spikes) > 10:
            print(f"      ... and {len(spikes) - 10} more spikes")
    else:
        print("    No spikes detected.")

    # Grad norm summary
    grad_norm = metrics["grad_norm"]
    valid_gn = grad_norm[~np.isnan(grad_norm)]
    if len(valid_gn) > 0:
        print(f"\n  Grad norm: mean={valid_gn.mean():.4f}, std={valid_gn.std():.4f}, "
              f"max={valid_gn.max():.4f}, current={valid_gn[-1]:.4f}")
        if valid_gn[-1] > 10 * valid_gn.mean():
            print("    --> WARNING: Current grad_norm is unusually high!")

    # LR summary
    lr = metrics["learning_rate"]
    valid_lr = lr[~np.isnan(lr)]
    if len(valid_lr) > 0:
        print(f"\n  Learning rate: current={valid_lr[-1]:.2e}, max={valid_lr.max():.2e}")

    print("\n" + "=" * 80)


def main():
    args = parse_args()

    # Load trainer state
    print(f"[info] Loading trainer state from: {args.output_dir}")
    trainer_state = load_trainer_state(args.output_dir)
    if trainer_state is None:
        print(f"[ERROR] trainer_state.json not found in {args.output_dir}")
        print("  Make sure the training has started and produced at least one log entry.")
        sys.exit(1)

    # Extract metrics
    metrics = extract_metrics(trainer_state)
    if not metrics or len(metrics.get("steps", [])) == 0:
        print("[ERROR] No training log entries found in trainer_state.json.")
        sys.exit(1)

    print(f"[info] Found {len(metrics['steps'])} log entries, steps {int(metrics['steps'][0])}-{int(metrics['steps'][-1])}")

    # Compute moving average and detect spikes
    ma = moving_average(metrics["action_loss"], args.ma_window)
    spikes = detect_spikes(metrics["action_loss"], ma, args.spike_threshold)

    # Determine save directory
    save_dir = args.save_dir
    if save_dir is None:
        save_dir = os.path.join(args.output_dir, "analysis")

    # Create plots
    print("\n[plots] Generating plots...")
    try:
        create_plots(metrics, save_dir, args.ma_window)
    except Exception as e:
        print(f"  [WARNING] Plot generation failed: {e}")
        print("  Continuing with text summary...")

    # Print summary
    print_summary(metrics, args.ma_window, args.trend_window, args.spike_threshold, spikes)

    # Save analysis results as JSON
    os.makedirs(save_dir, exist_ok=True)
    analysis = {
        "output_dir": args.output_dir,
        "total_steps": int(len(metrics["steps"])),
        "step_range": [int(metrics["steps"][0]), int(metrics["steps"][-1])] if len(metrics["steps"]) > 0 else [],
        "current_action_loss": float(metrics["action_loss"][-1]) if len(metrics["action_loss"]) > 0 else None,
        "current_ma_loss": float(ma[-1]) if len(ma) > 0 else None,
        "min_action_loss": float(metrics["action_loss"].min()) if len(metrics["action_loss"]) > 0 else None,
        "num_spikes": len(spikes),
        "spikes": spikes[:20],
    }

    n_trend = min(args.trend_window, len(metrics["steps"]))
    if n_trend >= 10:
        analysis["trend"] = linear_trend(metrics["steps"][-n_trend:], metrics["action_loss"][-n_trend:])

    out_path = os.path.join(save_dir, "loss_analysis.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)
    print(f"\nAnalysis JSON saved to: {out_path}")


if __name__ == "__main__":
    main()
