#!/usr/bin/env python3
"""
分析 DDP 多卡训练的 data audit 日志，检查各 rank 采样分布和图像有效性。
运行: cd <repo> && uv run python tools/training_eval_diagnostics/analyze_data_audit_logs.py --audit_dir <dir>
"""
import argparse
import json
from pathlib import Path
from collections import defaultdict


def load_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Analyze per-rank data audit logs for DDP sampling and image validity.")
    parser.add_argument("--audit_dir", required=True, help="Directory containing rank_*/batch_audit.jsonl")
    args = parser.parse_args()

    audit_dir = Path(args.audit_dir)
    rank_dirs = sorted([p for p in audit_dir.glob("rank_*") if p.is_dir()])

    summary = {
        "audit_dir": str(audit_dir),
        "num_ranks_found": len(rank_dirs),
        "ranks": {},
        "cross_rank": {},
    }

    all_rows_by_rank = {}
    for rank_dir in rank_dirs:
        rank_name = rank_dir.name
        jsonl_path = rank_dir / "batch_audit.jsonl"
        rows = load_jsonl(jsonl_path)
        all_rows_by_rank[rank_name] = rows

        total_samples = 0
        invalid_range_count = 0
        instruction_hashes = set()
        image_hashes = set()

        for row in rows:
            for sample in row.get("samples", []):
                total_samples += 1
                img_min = sample.get("image_min", 0)
                img_max = sample.get("image_max", 0)
                if img_min < 0 or img_max > 255:
                    invalid_range_count += 1
                ih = sample.get("instruction_hash")
                mh = sample.get("image_hash")
                if ih:
                    instruction_hashes.add(ih)
                if mh:
                    image_hashes.add(mh)

        summary["ranks"][rank_name] = {
            "num_batches_logged": len(rows),
            "total_samples_logged": total_samples,
            "invalid_image_range_samples": invalid_range_count,
            "unique_instruction_hashes": len(instruction_hashes),
            "unique_image_hashes": len(image_hashes),
            "jsonl_path": str(jsonl_path),
        }

    # Cross-rank overlap analysis by audit_idx for sample_idx=0
    by_audit_idx = defaultdict(list)
    for rank_name, rows in all_rows_by_rank.items():
        for row in rows:
            audit_idx = row.get("audit_idx")
            samples = row.get("samples", [])
            if not samples:
                continue
            s0 = samples[0]
            by_audit_idx[audit_idx].append({
                "rank": rank_name,
                "instruction_hash": s0.get("instruction_hash"),
                "image_hash": s0.get("image_hash"),
            })

    total_compare_groups = 0
    groups_with_same_instruction = 0
    groups_with_same_image = 0

    for audit_idx, records in sorted(by_audit_idx.items(), key=lambda x: (x[0] is None, x[0])):
        if len(records) < 2:
            continue
        total_compare_groups += 1
        instr = [r.get("instruction_hash") for r in records if r.get("instruction_hash")]
        imgs = [r.get("image_hash") for r in records if r.get("image_hash")]
        if len(instr) > 1 and len(set(instr)) < len(instr):
            groups_with_same_instruction += 1
        if len(imgs) > 1 and len(set(imgs)) < len(imgs):
            groups_with_same_image += 1

    summary["cross_rank"] = {
        "groups_compared": total_compare_groups,
        "groups_with_same_instruction_hash": groups_with_same_instruction,
        "groups_with_same_image_hash": groups_with_same_image,
        "same_instruction_ratio": (groups_with_same_instruction / total_compare_groups) if total_compare_groups > 0 else 0.0,
        "same_image_ratio": (groups_with_same_image / total_compare_groups) if total_compare_groups > 0 else 0.0,
    }

    summary_json = audit_dir / "audit_summary.json"
    summary_txt = audit_dir / "audit_summary.txt"

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append(f"Audit dir: {audit_dir}")
    lines.append(f"Ranks found: {summary['num_ranks_found']}")
    lines.append("")
    lines.append("Per-rank stats:")
    for rank_name, stats in summary["ranks"].items():
        lines.append(
            f"- {rank_name}: batches={stats['num_batches_logged']}, samples={stats['total_samples_logged']}, "
            f"invalid_img_range={stats['invalid_image_range_samples']}, "
            f"unique_instr={stats['unique_instruction_hashes']}, unique_img={stats['unique_image_hashes']}"
        )
    lines.append("")
    lines.append("Cross-rank overlap (sample0 by audit_idx):")
    lines.append(
        f"- groups={summary['cross_rank']['groups_compared']}, "
        f"same_instruction={summary['cross_rank']['groups_with_same_instruction_hash']} "
        f"({summary['cross_rank']['same_instruction_ratio']:.3f}), "
        f"same_image={summary['cross_rank']['groups_with_same_image_hash']} "
        f"({summary['cross_rank']['same_image_ratio']:.3f})"
    )

    report = "\n".join(lines)
    with summary_txt.open("w", encoding="utf-8") as f:
        f.write(report + "\n")

    print(report)
    print(f"\nSaved summary: {summary_json}")
    print(f"Saved report: {summary_txt}")


if __name__ == "__main__":
    main()
