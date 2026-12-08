import numpy as np


def trajectory_to_discrete_actions_close_to_goal(
    trajectory,
    step_size=0.25,
    turn_angle_deg=15,
    lookahead=1,
    pos_tolerance=0.2,
    max_actions=64,
    yaw_unit="auto",
    positive_yaw_action=2,
    final_yaw_alignment_distance_m=None,
):
    """
    Convert a continuous local trajectory to simulator-native discrete actions.

    Action ids are simulator-native. Do not read ids 2/3 as universal semantic
    left/right; use ``positive_yaw_action`` to know which id increases the
    model-frame yaw coordinate.

    positive_yaw_action:
        Which simulator-native action increases the trajectory yaw coordinate.
        After Habitat observations are converted into Enactive training coordinates
        (+y/+yaw = physical left), Habitat TURN_LEFT/action 2 increases model
        yaw and TURN_RIGHT/action 3 decreases it.
    """
    traj = np.asarray(trajectory)
    if traj.ndim != 2 or traj.shape[1] < 2:
        raise ValueError("trajectory must have shape (N, 2+) with at least x,y")

    traj_xy = traj[:, :2]
    goal_yaw = None

    if yaw_unit not in ("auto", "degree", "radian"):
        raise ValueError("yaw_unit must be one of: auto, degree, radian")

    if traj.shape[1] >= 4:
        yaw_values = traj[:, 3]
        if yaw_unit == "degree":
            yaw_scale_is_degree = True
        elif yaw_unit == "radian":
            yaw_scale_is_degree = False
        else:
            yaw_scale_is_degree = np.nanmax(np.abs(yaw_values)) > (2 * np.pi + 1e-3)
        yaw_to_rad = np.deg2rad if yaw_scale_is_degree else (lambda x: x)
        yaw = yaw_to_rad(yaw_values[0])
        goal_yaw = yaw_to_rad(yaw_values[-1])
    else:
        yaw = 0.0

    if len(traj_xy) < 2:
        return []

    actions = []
    pos = traj_xy[0].astype(np.float64)
    turn_angle_rad = np.deg2rad(turn_angle_deg)
    goal = traj_xy[-1]

    # 先按可执行步长重采样，避免对过密/抖动 waypoint 过拟合
    def _resample_path(path_xy, min_spacing):
        if len(path_xy) <= 2:
            return path_xy.astype(np.float64)
        sampled = [path_xy[0].astype(np.float64)]
        accum = 0.0
        last = path_xy[0].astype(np.float64)
        for idx in range(1, len(path_xy)):
            curr = path_xy[idx].astype(np.float64)
            seg_len = float(np.linalg.norm(curr - last))
            accum += seg_len
            if accum >= min_spacing:
                sampled.append(curr)
                accum = 0.0
            last = curr
        if np.linalg.norm(sampled[-1] - path_xy[-1]) > 1e-6:
            sampled.append(path_xy[-1].astype(np.float64))
        return np.asarray(sampled, dtype=np.float64)

    track_xy = _resample_path(traj_xy, min_spacing=max(step_size * 0.8, 0.12))
    goal = track_xy[-1]
    total_xy_displacement = float(np.linalg.norm(track_xy[-1] - track_xy[0]))
    yaw_alignment_distance = (
        max(0.05, step_size * 0.5)
        if final_yaw_alignment_distance_m is None
        else final_yaw_alignment_distance_m
    )
    allow_final_yaw_alignment = total_xy_displacement <= yaw_alignment_distance
    waypoint_idx = 1
    no_progress_steps = 0
    max_no_progress_steps = 12
    waypoint_reach_tolerance = min(pos_tolerance, max(0.05, step_size * 0.75))
    lookahead_distance = step_size * max(1.0, float(lookahead))

    def normalize_angle(angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def apply_action(curr_pos, curr_yaw, action):
        if action == 1:
            next_pos = curr_pos + step_size * np.array([np.cos(curr_yaw), np.sin(curr_yaw)])
            return next_pos, curr_yaw
        if action == 2:
            sign = 1.0 if positive_yaw_action == 2 else -1.0
            return curr_pos, normalize_angle(curr_yaw + sign * turn_angle_rad)
        sign = 1.0 if positive_yaw_action == 3 else -1.0
        return curr_pos, normalize_angle(curr_yaw + sign * turn_angle_rad)

    def turn_action_for_yaw_sign(sign):
        if sign > 0:
            return 2 if positive_yaw_action == 2 else 3
        return 3 if positive_yaw_action == 2 else 2

    def append_final_turns(curr_yaw, remain_budget):
        if goal_yaw is None or remain_budget <= 0:
            return [], curr_yaw
        delta = normalize_angle(goal_yaw - curr_yaw)
        n_turns = int(round(delta / turn_angle_rad))
        if n_turns == 0:
            return [], curr_yaw
        n_turns = int(np.clip(n_turns, -remain_budget, remain_budget))
        if n_turns > 0:
            extra_actions = [turn_action_for_yaw_sign(1)] * n_turns
        else:
            extra_actions = [turn_action_for_yaw_sign(-1)] * (-n_turns)
        final_yaw = normalize_angle(curr_yaw + n_turns * turn_angle_rad)
        return extra_actions, final_yaw

    while len(actions) < max_actions:
        if waypoint_idx >= len(track_xy):
            break

        if np.linalg.norm(pos - goal) <= pos_tolerance:
            if goal_yaw is None or not allow_final_yaw_alignment:
                break
            yaw_err_to_goal = abs(normalize_angle(goal_yaw - yaw))
            if yaw_err_to_goal <= turn_angle_rad * 0.5:
                break
            action = turn_action_for_yaw_sign(normalize_angle(goal_yaw - yaw))
            actions.append(action)
            pos, yaw = apply_action(pos, yaw, action)
            continue

        while waypoint_idx < len(track_xy) and np.linalg.norm(pos - track_xy[waypoint_idx]) <= waypoint_reach_tolerance:
            waypoint_idx += 1
            no_progress_steps = 0
        if waypoint_idx >= len(track_xy):
            break

        target_idx = waypoint_idx
        covered_length = 0.0
        while target_idx < len(track_xy) - 1 and covered_length < lookahead_distance:
            seg = track_xy[target_idx + 1] - track_xy[target_idx]
            covered_length += float(np.linalg.norm(seg))
            target_idx += 1
        target = track_xy[target_idx]

        to_target = target - pos
        target_dist = float(np.linalg.norm(to_target))
        if target_dist < 1e-8:
            waypoint_idx = min(waypoint_idx + 1, len(track_xy) - 1)
            continue

        target_yaw = np.arctan2(to_target[1], to_target[0])
        yaw_err = normalize_angle(target_yaw - yaw)
        turn_threshold = turn_angle_rad * 0.5

        if yaw_err > turn_threshold:
            action = turn_action_for_yaw_sign(1)
            next_pos, next_yaw = apply_action(pos, yaw, action)
        elif yaw_err < -turn_threshold:
            action = turn_action_for_yaw_sign(-1)
            next_pos, next_yaw = apply_action(pos, yaw, action)
        else:
            forward_pos, forward_yaw = apply_action(pos, yaw, 1)
            forward_target_dist = float(np.linalg.norm(target - forward_pos))
            if forward_target_dist <= target_dist + 1e-3:
                action = 1
                next_pos, next_yaw = forward_pos, forward_yaw
            else:
                neg_action = turn_action_for_yaw_sign(-1)
                pos_action = turn_action_for_yaw_sign(1)
                neg_pos, neg_yaw = apply_action(pos, yaw, neg_action)
                pos_pos, pos_yaw = apply_action(pos, yaw, pos_action)
                neg_err = abs(normalize_angle(np.arctan2((target - neg_pos)[1], (target - neg_pos)[0]) - neg_yaw))
                pos_err = abs(normalize_angle(np.arctan2((target - pos_pos)[1], (target - pos_pos)[0]) - pos_yaw))
                if neg_err <= pos_err:
                    action, next_pos, next_yaw = neg_action, neg_pos, neg_yaw
                else:
                    action, next_pos, next_yaw = pos_action, pos_pos, pos_yaw

        actions.append(action)
        prev_dist_to_waypoint = np.linalg.norm(pos - track_xy[waypoint_idx])
        pos, yaw = next_pos, next_yaw
        new_dist_to_waypoint = np.linalg.norm(pos - track_xy[waypoint_idx])

        if new_dist_to_waypoint <= prev_dist_to_waypoint - 1e-4:
            no_progress_steps = 0
        else:
            no_progress_steps += 1

        if no_progress_steps >= max_no_progress_steps:
            break

    # Moving path chunks should follow XY only. The model's terminal yaw is noisy
    # enough that chasing it can inject an extra turn after an otherwise straight segment.
    if allow_final_yaw_alignment and len(actions) < max_actions:
        extra_actions, yaw = append_final_turns(yaw, max_actions - len(actions))
        actions.extend(extra_actions)

    return actions
