# SpaceMind Embodiment & Task Onboarding Guide

> **Status**: Living Document (`v0.1`) — Universal checklist for integrating new robots, simulators, and manipulation tasks into SpaceMind without violating architectural invariants.

---

## Part A: Onboarding a New Robot or Simulator (Embodiment)

All backend-specific code lives strictly in `L5` (`adapters/<backend>/`) plus declarative config and prompt overlays. `L0–L4` must remain completely unaware of the new backend.

### 1. Minimal Surface Area
- Implement `RobotAdapter` (and `CaptureCapablePort` only if the embodiment performs dual-arm capture/handoff) from `src/contracts/robot.py` inside `adapters/<new_backend>/`.
- Register an `AdapterPluginSpec` in `adapters/registry.py`.
- Add declarative configuration in `configs/envs/<new_env>.yaml` and a concise environment prompt overlay in `src/prompts/envs/<new_env>.yaml`.
- Keep all files within `scripts/check_module_hygiene.py` limits (max 700 lines/file, max 150 lines/function, zero cross-object private access, zero silent broad `except`).

### 2. Embodiment Contract Checklist

| Area | Mandatory Verification |
| --- | --- |
| **Coordinate Frames** | Define active task-frame origin, handedness, approach axis, and jaw axis explicitly. Whenever a dynamic frame is calibrated or re-anchored, increment `frame_epoch` so stale 3D grounding caches invalidate automatically. |
| **Kinematics & Limits** | Verify `SerialChain` FK/IK agrees with the hardware/simulator model (position $< 1\text{ mm}$, rotation $< 0.5^\circ$). Clamp joint targets to safe model bounds on **every** command path (`move_cartesian`, `step_joint_targets`, `actuate_gripper`, `wait_seconds`), since contact loads can push measured joints slightly past nominal stops. |
| **Capabilities Truthfulness** | Populate `Capabilities` and `ArmSpec` accurately (`control_hz`, `supports_joint_servo`, `has_depth`, `has_wrist_wrench`, `gripper_empty_band_m`, workspace bounds). Never fake capabilities the hardware lacks. |
| **Zero-Privileged Boundary** | `observe_hardware()` may return only onboard cameras/depth, joint encoders, wrist wrench, gripper/clamp readings, and public profile metadata. Keep benchmark scoring, ground-truth states, and milestones strictly inside `collect_evaluation()`. |
| **Sensors & Camera Calibration** | Verify camera intrinsics, extrinsics (including wrist mount offset and tilt), depth scaling, and invalid-depth masking on a known visual target before running closed-loop VLM trials. |
| **Multi-Arm / Floating-Base Support** | If a support arm, mobile base, or compliant jig holds the workpiece, expose its live proprioception in `HardwareSnapshot` and design support stabilization to decouple from active-arm relative motion (see [Debugging Principles](debugging_principles.md#gate-1--reference-frame-audit-world-vs-target-relative)). |
| **Graceful Lifecycle** | Ensure `connect()`, `stop()`, and `close()` cleanly release hardware/network resources and leave the robot safe on interruption. |

### 3. Embodiment Acceptance Gate
1. `python scripts/check_architecture_deps.py` -> `0 violations, 0 cycles`.
2. `python scripts/check_module_hygiene.py` -> `0 violations`.
3. Add adapter unit tests in `tests/adapters/` covering contract compliance, joint-limit clamping, frame-epoch invalidation, and zero-privileged leakage.
4. Run deterministic single-skill smoke checks via `evals/debug_skill.py` before full VLM episodes.

---

## Part B: Onboarding a New Task or Mechanism

### Step 1 — Physical & Geometric Decomposition (Before Writing Code)
Document the governing physics of the task first:
- **Degrees of Freedom & Constraints**: Linear slide, revolute hinge, helical thread, cylindrical bore, keyed slot, detent, or multi-stage coupling.
- **Contact Geometry & Friction Regime**: Nominal clearance, lead-in chamfer angle $\alpha$ vs. friction coefficient $\mu$ (check whether $\mu > \tan\alpha$ self-locks!), detent/breakaway forces, backstop stiffness, and seating tolerances.
- **Workspace & Margin Envelope**: Verify whether the full trajectory—including elastic target deflection—keeps every joint away from hard stops and singularities.
- **Irreversible Failure Modes**: Identify where a drop, wedging, or collision becomes unrecoverable (e.g., zero-gravity drift) so grasp centering and clearance heights are designed conservatively.

### Step 2 — Reuse-First Skill Architecture
Always follow this strict precedence order:
1. **Compose Existing Primitives & 5 Generic Skills**: Most rigid/contact tasks map directly onto the 5 primitives (`move`, `rotate`, `gripper`, `wait`, `home`) and the 5 generic `MechanismSkill`s (`alignment_move`, `linear_pull_push`, `keyed_insertion`, `fastener_actuation`, `capture_handoff`).
2. **Extend Existing Skill Only via General Physical Principles**: If a task exposes a physical gap (e.g., chamfer self-locking, pre-entered bore confinement, target-relative motion), upgrade the generic skill using pure sensor physics that benefits all robots and tasks.
3. **Add a New `L2` Skill Only for a New Interaction Class**: Create a new `MechanismSkill` subclass in `src/skills/` + register in `src/skills/registry.py` + add a card in `src/prompts/skills/<skill>.yaml` *only* when the physical interaction class itself is fundamentally distinct.
4. **Never Hardcode Task Logic**: Do not add task-ID switches, part dimensions, or fixture coordinates in `L2`, `L4`, or base prompts.

### Step 3 — Perception, Grounding & Observability Audit
- **Disambiguation**: If the workspace contains visually similar neighbors (multiple holes, bolts, or switches), verify that task prompts carry clear spatial/landmark/exclusion cues and that the visual locator sees both `subgoal.target` and `subgoal.subgoal` context.
- **Observable Transition Signatures**: Confirm every subgoal boundary has an objective sensor/visual signature (e.g., `holding_inferred` + `jaw_separation` for grasp; travel + force drop for extraction; relative-frame arrest under load + visual flushness for seating).
- **Parallax Awareness**: Check close-up camera FOV at both high standoff and near-contact heights so held parts do not mislead localization or verification.

### Step 4 — Staged Verification Ladder (Cheapest to Most Expensive)
Progress upward only after each lower rung passes cleanly:

1. **Rung 1 — Synthetic Unit Tests (`tests/skills/`, `tests/core/`)**: Test new physical invariants on minimal analytical/mock contact ports (< 5 seconds).
2. **Rung 2 — Offline Deterministic Physics Matrix**: Verify the skill from reproducible pre-contact checkpoints across nominal + realistic grounding offsets, **plus** regressions on previously verified contrasting tasks.
3. **Rung 3 — End-to-End Closed-Loop VLM Evaluation**: Run with full rendering, full camera set, and zero privileged hints; inspect both visual frames and receipts at every phase transition.

### Step 5 — Iterative Documentation
Whenever onboarding a new embodiment or task uncovers a recurring contract pitfall or physical law, fold the general principle back into [Debugging Principles](debugging_principles.md) or this guide so subsequent tasks benefit automatically.
