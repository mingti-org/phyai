#!/usr/bin/env python3
"""
分析 eval 推理结果（路径长度、成功率、误差分布等）。
运行: cd <repo> && uv run python tools/training_eval_diagnostics/analyze_eval_results.py
"""

import re
import math
import numpy as np
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FILE = str(REPO_ROOT / "outputs/eval/eval-TT-ckpt7000-steps10-nocfg_gtgoal_off_sanity_off/inference_metrics_detailed.txt")

def parse_file(path):
    with open(path, 'r') as f:
        text = f.read()

    # Split by sample separator
    blocks = text.split('----------------------------------------------------------------------')

    samples = []
    for block in blocks:
        block = block.strip()
        if not block or 'Sample ' not in block:
            continue

        s = {}

        # Sample ID
        m = re.search(r'Sample (\d+):', block)
        if m:
            s['id'] = m.group(1)

        # Instruction
        m = re.search(r"Instruction: \['(.+?)'\s*\]", block, re.DOTALL)
        if m:
            s['instruction'] = m.group(1).strip()
        else:
            s['instruction'] = "(unparsed)"

        # ADE
        m = re.search(r'Average Displacement Error:([\d.]+)', block)
        if m:
            s['ade'] = float(m.group(1))

        # FDE
        m = re.search(r'Final Displacement Error:\s*([\d.]+)', block)
        if m:
            s['fde'] = float(m.group(1))

        # First-Half ADE
        m = re.search(r'First-Half ADE.*?:\s*([\d.]+)', block)
        if m:
            s['first_half_ade'] = float(m.group(1))

        # Midpoint FDE
        m = re.search(r'Midpoint FDE.*?:\s*([\d.]+)', block)
        if m:
            s['midpoint_fde'] = float(m.group(1))

        # Length ratio
        m = re.search(r'Pred/GT Length Ratio:\s*([\d.]+)\s*\(Pred:([\d.]+)m / GT:([\d.]+)m\)', block)
        if m:
            s['length_ratio'] = float(m.group(1))
            s['pred_length'] = float(m.group(2))
            s['gt_length'] = float(m.group(3))

        # Success flags
        s['traj_success'] = 'Trajectory Success (FDE):YES' in block
        s['half_traj_success'] = 'Half-Trajectory Success: YES' in block
        s['goal_success'] = 'Goal Success (<20cm):    YES' in block

        # Parse trajectories
        pred_traj = []
        gt_traj = []
        for line in block.split('\n'):
            m = re.match(r'\s+(\d+)\s*\|\s*\(\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\)\s*\|\s*\(\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\)', line)
            if m:
                int(m.group(1))
                pred_traj.append((float(m.group(2)), float(m.group(3)), float(m.group(4))))
                gt_traj.append((float(m.group(5)), float(m.group(6)), float(m.group(7))))

        s['pred_traj'] = pred_traj
        s['gt_traj'] = gt_traj

        if 'ade' in s:
            samples.append(s)

    return samples

def compute_yaw_stats(traj):
    """Compute yaw range and total yaw change for a trajectory."""
    if not traj:
        return 0, 0, 0, 0
    yaws = [t[2] for t in traj]
    yaw_min = min(yaws)
    yaw_max = max(yaws)
    yaw_range = yaw_max - yaw_min
    # Total absolute yaw change
    total_yaw_change = sum(abs(yaws[i] - yaws[i-1]) for i in range(1, len(yaws)))
    return yaw_min, yaw_max, yaw_range, total_yaw_change

def compute_path_length(traj):
    """Compute total path length from trajectory points."""
    if len(traj) < 2:
        return 0
    total = 0
    for i in range(1, len(traj)):
        dx = traj[i][0] - traj[i-1][0]
        dy = traj[i][1] - traj[i-1][1]
        total += math.sqrt(dx*dx + dy*dy)
    return total

def count_turns(traj, threshold=3.0):
    """Count significant yaw direction changes."""
    if len(traj) < 3:
        return 0
    yaws = [t[2] for t in traj]
    turns = 0
    for i in range(2, len(yaws)):
        d1 = yaws[i-1] - yaws[i-2]
        d2 = yaws[i] - yaws[i-1]
        if abs(d1) > 0.5 and abs(d2) > 0.5 and d1 * d2 < 0:
            turns += 1
    return turns

def main():
    samples = parse_file(FILE)
    print(f"Total samples parsed: {len(samples)}")

    # ======================================================================
    # 1. OVERALL STATISTICS
    # ======================================================================
    ades = [s['ade'] for s in samples]
    fdes = [s['fde'] for s in samples]
    length_ratios = [s['length_ratio'] for s in samples if 'length_ratio' in s]
    gt_lengths = [s['gt_length'] for s in samples if 'gt_length' in s]
    pred_lengths = [s['pred_length'] for s in samples if 'pred_length' in s]

    print("\n" + "="*80)
    print("OVERALL STATISTICS")
    print("="*80)
    print(f"  ADE:  mean={np.mean(ades):.4f}, median={np.median(ades):.4f}, std={np.std(ades):.4f}, min={np.min(ades):.4f}, max={np.max(ades):.4f}")
    print(f"  FDE:  mean={np.mean(fdes):.4f}, median={np.median(fdes):.4f}, std={np.std(fdes):.4f}, min={np.min(fdes):.4f}, max={np.max(fdes):.4f}")
    print(f"  Length Ratio: mean={np.mean(length_ratios):.2f}, median={np.median(length_ratios):.2f}, std={np.std(length_ratios):.2f}")
    print(f"  GT Path Length: mean={np.mean(gt_lengths):.2f}m, median={np.median(gt_lengths):.2f}m")
    print(f"  Pred Path Length: mean={np.mean(pred_lengths):.2f}m, median={np.median(pred_lengths):.2f}m")

    traj_succ = sum(1 for s in samples if s['traj_success'])
    half_succ = sum(1 for s in samples if s['half_traj_success'])
    goal_succ = sum(1 for s in samples if s['goal_success'])
    print(f"\n  Trajectory Success Rate: {traj_succ}/{len(samples)} ({100*traj_succ/len(samples):.1f}%)")
    print(f"  Half-Trajectory Success Rate: {half_succ}/{len(samples)} ({100*half_succ/len(samples):.1f}%)")
    print(f"  Goal Success Rate: {goal_succ}/{len(samples)} ({100*goal_succ/len(samples):.1f}%)")

    # ======================================================================
    # 2. LENGTH RATIO DISTRIBUTION
    # ======================================================================
    print("\n" + "="*80)
    print("LENGTH RATIO DISTRIBUTION")
    print("="*80)
    too_short = [s for s in samples if 'length_ratio' in s and s['length_ratio'] < 0.5]
    short = [s for s in samples if 'length_ratio' in s and 0.5 <= s['length_ratio'] < 0.8]
    ok = [s for s in samples if 'length_ratio' in s and 0.8 <= s['length_ratio'] <= 1.2]
    long_ = [s for s in samples if 'length_ratio' in s and 1.2 < s['length_ratio'] <= 1.5]
    too_long = [s for s in samples if 'length_ratio' in s and s['length_ratio'] > 1.5]

    print(f"  < 0.5 (too short):  {len(too_short)} samples ({100*len(too_short)/len(samples):.0f}%)")
    print(f"  0.5-0.8 (short):    {len(short)} samples ({100*len(short)/len(samples):.0f}%)")
    print(f"  0.8-1.2 (good):     {len(ok)} samples ({100*len(ok)/len(samples):.0f}%)")
    print(f"  1.2-1.5 (long):     {len(long_)} samples ({100*len(long_)/len(samples):.0f}%)")
    print(f"  > 1.5 (too long):   {len(too_long)} samples ({100*len(too_long)/len(samples):.0f}%)")

    # Detail the too_long ones
    if too_long:
        print("\n  Too-long samples (ratio > 1.5):")
        for s in sorted(too_long, key=lambda x: -x['length_ratio']):
            print(f"    ID={s['id']}: ratio={s['length_ratio']:.2f} (pred={s['pred_length']:.2f}m, gt={s['gt_length']:.2f}m) ADE={s['ade']:.3f} FDE={s['fde']:.3f}")
            print(f"      Instruction: {s['instruction'][:120]}...")

    # ======================================================================
    # 3. TOP FAILURES BY ADE
    # ======================================================================
    print("\n" + "="*80)
    print("TOP 15 FAILURES BY ADE")
    print("="*80)
    sorted_ade = sorted(samples, key=lambda x: -x['ade'])
    for i, s in enumerate(sorted_ade[:15]):
        print(f"\n  #{i+1}: ID={s['id']}, ADE={s['ade']:.4f}m, FDE={s['fde']:.4f}m, LenRatio={s.get('length_ratio','N/A')}")
        print(f"    GT length={s.get('gt_length','?')}m, Pred length={s.get('pred_length','?')}m")
        print(f"    Instruction: {s['instruction'][:150]}")
        if s['gt_traj']:
            gt_yaw_min, gt_yaw_max, gt_yaw_range, gt_yaw_total = compute_yaw_stats(s['gt_traj'])
            pred_yaw_min, pred_yaw_max, pred_yaw_range, pred_yaw_total = compute_yaw_stats(s['pred_traj'])
            print(f"    GT yaw range: [{gt_yaw_min:.1f}, {gt_yaw_max:.1f}] (range={gt_yaw_range:.1f}deg, total_change={gt_yaw_total:.1f}deg)")
            print(f"    Pred yaw range: [{pred_yaw_min:.1f}, {pred_yaw_max:.1f}] (range={pred_yaw_range:.1f}deg, total_change={pred_yaw_total:.1f}deg)")

    # ======================================================================
    # 4. TOP SUCCESSES
    # ======================================================================
    print("\n" + "="*80)
    print("TOP 10 BEST SAMPLES BY ADE")
    print("="*80)
    sorted_best = sorted(samples, key=lambda x: x['ade'])
    for i, s in enumerate(sorted_best[:10]):
        print(f"\n  #{i+1}: ID={s['id']}, ADE={s['ade']:.4f}m, FDE={s['fde']:.4f}m, LenRatio={s.get('length_ratio','N/A')}")
        print(f"    GT length={s.get('gt_length','?')}m, Pred length={s.get('pred_length','?')}m")
        print(f"    TrajSuccess={s['traj_success']}, HalfSuccess={s['half_traj_success']}")
        print(f"    Instruction: {s['instruction'][:150]}")

    # ======================================================================
    # 5. YAW ANALYSIS
    # ======================================================================
    print("\n" + "="*80)
    print("YAW ANALYSIS")
    print("="*80)

    gt_yaw_ranges = []
    pred_yaw_ranges = []
    gt_yaw_totals = []
    pred_yaw_totals = []
    gt_yaw_all_min = []
    gt_yaw_all_max = []
    pred_yaw_all_min = []
    pred_yaw_all_max = []

    for s in samples:
        if s['gt_traj'] and s['pred_traj']:
            gt_ymin, gt_ymax, gt_yr, gt_yt = compute_yaw_stats(s['gt_traj'])
            pred_ymin, pred_ymax, pred_yr, pred_yt = compute_yaw_stats(s['pred_traj'])
            gt_yaw_ranges.append(gt_yr)
            pred_yaw_ranges.append(pred_yr)
            gt_yaw_totals.append(gt_yt)
            pred_yaw_totals.append(pred_yt)
            gt_yaw_all_min.append(gt_ymin)
            gt_yaw_all_max.append(gt_ymax)
            pred_yaw_all_min.append(pred_ymin)
            pred_yaw_all_max.append(pred_ymax)

    print(f"  GT yaw range:   mean={np.mean(gt_yaw_ranges):.1f}deg, median={np.median(gt_yaw_ranges):.1f}deg, max={np.max(gt_yaw_ranges):.1f}deg")
    print(f"  Pred yaw range: mean={np.mean(pred_yaw_ranges):.1f}deg, median={np.median(pred_yaw_ranges):.1f}deg, max={np.max(pred_yaw_ranges):.1f}deg")
    print(f"  GT total yaw change:   mean={np.mean(gt_yaw_totals):.1f}deg")
    print(f"  Pred total yaw change: mean={np.mean(pred_yaw_totals):.1f}deg")
    print(f"  GT yaw extremes:  min_across_all={min(gt_yaw_all_min):.1f}deg, max_across_all={max(gt_yaw_all_max):.1f}deg")
    print(f"  Pred yaw extremes: min_across_all={min(pred_yaw_all_min):.1f}deg, max_across_all={max(pred_yaw_all_max):.1f}deg")

    # Yaw compression ratio
    yaw_compression = [pred_yaw_ranges[i] / gt_yaw_ranges[i] if gt_yaw_ranges[i] > 1 else float('nan') for i in range(len(gt_yaw_ranges))]
    valid_yaw_comp = [c for c in yaw_compression if not math.isnan(c)]
    if valid_yaw_comp:
        print(f"  Yaw compression ratio (pred_range/gt_range, where gt_range>1deg): mean={np.mean(valid_yaw_comp):.2f}, median={np.median(valid_yaw_comp):.2f}")

    # ======================================================================
    # 6. CORRELATION ANALYSIS
    # ======================================================================
    print("\n" + "="*80)
    print("CORRELATION ANALYSIS")
    print("="*80)

    # GT length vs ADE
    gt_len_arr = np.array([s['gt_length'] for s in samples if 'gt_length' in s])
    ade_arr = np.array([s['ade'] for s in samples if 'gt_length' in s])
    fde_arr = np.array([s['fde'] for s in samples if 'gt_length' in s])

    if len(gt_len_arr) > 2:
        corr_len_ade = np.corrcoef(gt_len_arr, ade_arr)[0,1]
        corr_len_fde = np.corrcoef(gt_len_arr, fde_arr)[0,1]
        print(f"  Correlation(GT_length, ADE): {corr_len_ade:.4f}")
        print(f"  Correlation(GT_length, FDE): {corr_len_fde:.4f}")

    # GT yaw range vs ADE
    gt_yr_arr = np.array(gt_yaw_ranges)
    ade_arr2 = np.array([s['ade'] for s in samples if s['gt_traj'] and s['pred_traj']])
    fde_arr2 = np.array([s['fde'] for s in samples if s['gt_traj'] and s['pred_traj']])

    if len(gt_yr_arr) == len(ade_arr2) and len(gt_yr_arr) > 2:
        corr_yaw_ade = np.corrcoef(gt_yr_arr, ade_arr2)[0,1]
        corr_yaw_fde = np.corrcoef(gt_yr_arr, fde_arr2)[0,1]
        print(f"  Correlation(GT_yaw_range, ADE): {corr_yaw_ade:.4f}")
        print(f"  Correlation(GT_yaw_range, FDE): {corr_yaw_fde:.4f}")

    # GT total yaw change vs ADE
    gt_yt_arr = np.array(gt_yaw_totals)
    if len(gt_yt_arr) == len(ade_arr2) and len(gt_yt_arr) > 2:
        corr_yawt_ade = np.corrcoef(gt_yt_arr, ade_arr2)[0,1]
        corr_yawt_fde = np.corrcoef(gt_yt_arr, fde_arr2)[0,1]
        print(f"  Correlation(GT_total_yaw_change, ADE): {corr_yawt_ade:.4f}")
        print(f"  Correlation(GT_total_yaw_change, FDE): {corr_yawt_fde:.4f}")

    # Number of turns vs error
    gt_turns = [count_turns(s['gt_traj']) for s in samples if s['gt_traj']]
    if len(gt_turns) == len(ade_arr2):
        corr_turns_ade = np.corrcoef(np.array(gt_turns), ade_arr2)[0,1]
        print(f"  Correlation(GT_num_turns, ADE): {corr_turns_ade:.4f}")

    # ======================================================================
    # 7. ZERO/NEAR-ZERO GT LENGTH ANALYSIS (the "stay still" problem)
    # ======================================================================
    print("\n" + "="*80)
    print("ZERO/SHORT GT LENGTH ANALYSIS (gt_length < 0.3m)")
    print("="*80)
    zero_gt = [s for s in samples if 'gt_length' in s and s['gt_length'] < 0.3]
    nonzero_gt = [s for s in samples if 'gt_length' in s and s['gt_length'] >= 0.3]

    print(f"  Samples with GT length < 0.3m: {len(zero_gt)}")
    print(f"  Samples with GT length >= 0.3m: {len(nonzero_gt)}")

    if zero_gt:
        print(f"  Zero-GT ADE: mean={np.mean([s['ade'] for s in zero_gt]):.4f}")
        print(f"  Zero-GT FDE: mean={np.mean([s['fde'] for s in zero_gt]):.4f}")
        for s in zero_gt:
            print(f"    ID={s['id']}: gt_len={s['gt_length']:.2f}m, pred_len={s['pred_length']:.2f}m, ADE={s['ade']:.3f}, FDE={s['fde']:.3f}")
            print(f"      Instruction: {s['instruction'][:120]}")

    if nonzero_gt:
        print(f"  Non-zero GT ADE: mean={np.mean([s['ade'] for s in nonzero_gt]):.4f}")
        print(f"  Non-zero GT FDE: mean={np.mean([s['fde'] for s in nonzero_gt]):.4f}")

    # ======================================================================
    # 8. DIRECTION ERROR ANALYSIS
    # ======================================================================
    print("\n" + "="*80)
    print("DIRECTION ERROR (Pred endpoint direction vs GT endpoint direction)")
    print("="*80)

    for s in samples:
        if s['pred_traj'] and s['gt_traj'] and len(s['pred_traj']) >= 32 and len(s['gt_traj']) >= 32:
            pred_end = s['pred_traj'][-1]
            gt_end = s['gt_traj'][-1]
            pred_angle = math.degrees(math.atan2(pred_end[1], pred_end[0])) if (pred_end[0]**2 + pred_end[1]**2) > 0.01 else 0
            gt_angle = math.degrees(math.atan2(gt_end[1], gt_end[0])) if (gt_end[0]**2 + gt_end[1]**2) > 0.01 else 0
            s['pred_endpoint_angle'] = pred_angle
            s['gt_endpoint_angle'] = gt_angle
            s['endpoint_angle_error'] = abs(pred_angle - gt_angle)

    angle_errors = [s['endpoint_angle_error'] for s in samples if 'endpoint_angle_error' in s]
    if angle_errors:
        print(f"  Endpoint direction error: mean={np.mean(angle_errors):.1f}deg, median={np.median(angle_errors):.1f}deg")

        # Samples with large direction errors
        large_dir_err = [s for s in samples if s.get('endpoint_angle_error', 0) > 20]
        print(f"  Samples with direction error > 20deg: {len(large_dir_err)}")
        for s in sorted(large_dir_err, key=lambda x: -x['endpoint_angle_error'])[:10]:
            print(f"    ID={s['id']}: dir_err={s['endpoint_angle_error']:.1f}deg, ADE={s['ade']:.3f}, pred_angle={s['pred_endpoint_angle']:.1f}, gt_angle={s['gt_endpoint_angle']:.1f}")

    # ======================================================================
    # 9. INSTRUCTION LENGTH / COMPLEXITY ANALYSIS
    # ======================================================================
    print("\n" + "="*80)
    print("INSTRUCTION COMPLEXITY ANALYSIS")
    print("="*80)

    # Count turn words
    turn_words = ['turn', 'left', 'right']
    for s in samples:
        instr_lower = s.get('instruction', '').lower()
        s['num_turn_words'] = sum(instr_lower.count(w) for w in turn_words)
        s['instr_length'] = len(s.get('instruction', ''))

    turn_counts = [s['num_turn_words'] for s in samples]
    instr_lens = [s['instr_length'] for s in samples]

    corr_turnwords_ade = np.corrcoef(np.array(turn_counts), np.array(ades))[0,1]
    corr_instrlen_ade = np.corrcoef(np.array(instr_lens), np.array(ades))[0,1]
    print(f"  Correlation(turn_word_count, ADE): {corr_turnwords_ade:.4f}")
    print(f"  Correlation(instruction_length, ADE): {corr_instrlen_ade:.4f}")

    # Bucket by turn word count
    for threshold in [0, 2, 4, 6]:
        bucket = [s for s in samples if s['num_turn_words'] >= threshold and s['num_turn_words'] < threshold + 2]
        if bucket:
            print(f"  Turn words [{threshold}-{threshold+1}]: n={len(bucket)}, mean_ADE={np.mean([s['ade'] for s in bucket]):.4f}, mean_FDE={np.mean([s['fde'] for s in bucket]):.4f}")

    # ======================================================================
    # 10. GT LENGTH BUCKETS
    # ======================================================================
    print("\n" + "="*80)
    print("ERROR BY GT LENGTH BUCKETS")
    print("="*80)

    buckets = [(0, 0.3, "tiny (<0.3m)"), (0.3, 0.8, "short (0.3-0.8m)"), (0.8, 1.3, "medium (0.8-1.3m)"),
               (1.3, 1.7, "long (1.3-1.7m)"), (1.7, 3.0, "very long (1.7-3.0m)")]

    for lo, hi, label in buckets:
        bucket = [s for s in samples if 'gt_length' in s and lo <= s['gt_length'] < hi]
        if bucket:
            mean_ade = np.mean([s['ade'] for s in bucket])
            mean_fde = np.mean([s['fde'] for s in bucket])
            mean_lr = np.mean([s['length_ratio'] for s in bucket])
            succ = sum(1 for s in bucket if s['traj_success'])
            print(f"  {label:25s}: n={len(bucket):2d}, ADE={mean_ade:.4f}, FDE={mean_fde:.4f}, LenRatio={mean_lr:.2f}, TrajSucc={succ}/{len(bucket)}")

    # ======================================================================
    # 11. PER-STEP ERROR GROWTH
    # ======================================================================
    print("\n" + "="*80)
    print("PER-STEP ERROR GROWTH (averaged across all samples)")
    print("="*80)

    step_errors = defaultdict(list)
    step_yaw_errors = defaultdict(list)

    for s in samples:
        for i, (pt, gt) in enumerate(zip(s['pred_traj'], s['gt_traj'])):
            dist = math.sqrt((pt[0]-gt[0])**2 + (pt[1]-gt[1])**2)
            yaw_err = abs(pt[2] - gt[2])
            step_errors[i].append(dist)
            step_yaw_errors[i].append(yaw_err)

    for step in [0, 4, 8, 12, 16, 20, 24, 28, 31]:
        if step in step_errors:
            print(f"  Step {step:2d}: pos_err={np.mean(step_errors[step]):.4f}m, yaw_err={np.mean(step_yaw_errors[step]):.1f}deg")

    # ======================================================================
    # 12. DETAILED PATTERN: WHERE DOES THE MODEL GO WRONG?
    # ======================================================================
    print("\n" + "="*80)
    print("FAILURE PATTERN SUMMARY")
    print("="*80)

    # Categorize failures
    cant_stop = [s for s in samples if 'gt_length' in s and s['gt_length'] < 0.3 and s['pred_length'] > 0.5]
    too_short_path = [s for s in samples if 'length_ratio' in s and s['length_ratio'] < 0.7 and s['gt_length'] >= 0.5]
    wrong_dir = [s for s in samples if s.get('endpoint_angle_error', 0) > 30 and s.get('gt_length', 0) >= 0.5]
    yaw_compress = []
    for s in samples:
        if s['gt_traj'] and s['pred_traj']:
            _, _, gt_yr, _ = compute_yaw_stats(s['gt_traj'])
            _, _, pred_yr, _ = compute_yaw_stats(s['pred_traj'])
            if gt_yr > 20 and pred_yr < gt_yr * 0.5:
                yaw_compress.append(s)

    print(f"  Can't stop (gt<0.3m, pred>0.5m):              {len(cant_stop)} samples")
    print(f"  Too-short path (ratio<0.7, gt>=0.5m):         {len(too_short_path)} samples")
    print(f"  Wrong direction (angle_err>30deg, gt>=0.5m):   {len(wrong_dir)} samples")
    print(f"  Yaw compression (pred_range < 50% gt_range):   {len(yaw_compress)} samples")

    if cant_stop:
        print("\n  'Can't stop' samples:")
        for s in cant_stop:
            print(f"    ID={s['id']}: gt_len={s['gt_length']:.2f}m, pred_len={s['pred_length']:.2f}m")
            print(f"      {s['instruction'][:120]}")

    if yaw_compress:
        print("\n  'Yaw compression' samples:")
        for s in yaw_compress:
            _, _, gt_yr, _ = compute_yaw_stats(s['gt_traj'])
            _, _, pred_yr, _ = compute_yaw_stats(s['pred_traj'])
            print(f"    ID={s['id']}: gt_yaw_range={gt_yr:.1f}deg, pred_yaw_range={pred_yr:.1f}deg, ADE={s['ade']:.3f}")
            print(f"      {s['instruction'][:120]}")

if __name__ == '__main__':
    main()
