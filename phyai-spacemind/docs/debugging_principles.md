# SpaceMind Control & System Debugging Principles

> **Status**: Living Document (`v0.1`) — Simulator- and robot-agnostic engineering guide.
> **Evolution Rule**: Refine principles whenever real debugging exposes a deeper structural law. Keep all rules general; record simulator- or hardware-specific incidents only as brief, distilled *Illustrative Cases* in Section 4, never as hardcoded thresholds or platform-specific patches.

---

## 1. Triage by Failure Layer Before Touching Code

Every closed-loop manipulation failure originates in one of four layers. Identify the true originating layer **first**, using both raw images and numeric telemetry:

| Layer | Typical Symptoms | Primary Evidence to Inspect |
| --- | --- | --- |
| **1. Perception & Grounding** | Wrong target selected, systematic XY offset, depth jump onto background/foreground | Multi-view raw RGB, 2D boxes, RGB-D 3D projection, `cluster_span_mm`, camera extrinsics & parallax |
| **2. Deliberation & Sequencing** | Premature `done`, skipped step after a rejected batch, wrong skill/direction chosen, stale anchor | Planner subgoals, executor call trace (including rejected proposals!), monitor/verifier verdicts |
| **3. Deterministic Control & Physics** | Rim jam, false bottom-out, oscillation, slip, joint-limit arrest, unload pull-out | High-rate wrist wrench trace, per-joint positions & margins, relative motion, active contact pairs |
| **4. Adapter, Asset & Contract** | Joint-limit API errors, axis sign flips, stale frame epoch, unphysical collision geometry | Adapter command clamping, URDF/MJCF/CAD geometry & friction cones, `Capabilities` declaration |

**Strict Cross-Layer Rule**:
- Never patch a perception or planner error inside a low-level controller.
- Never mask a low-level physics/kinematics bug with prompt engineering or retry loops.
- Always inspect **both** rendered/camera images **and** numeric coordinates/telemetry together: wrist-camera offset and tilt introduce strong parallax that frequently makes an aligned tool look visually offset from a background feature.

---

## 2. The Four Mandatory Debugging Gates

### Gate 1 — Reference Frame Audit (World vs. Target-Relative)

Whenever the workpiece is not rigidly bolted to the robot base (floating-base spacecraft, dual-arm handoff, compliant jig, mobile base, articulated fixture):

- **World/static-frame displacements lie**: If a support arm lifts, braces, or deflects by $\Delta x_{\text{support}}$ while the active arm pushes by $\Delta x_{\text{active}}$, static-frame travel $\Delta x_{\text{active}}$ mixes workpiece motion with real insertion/actuation progress.
  - *Failure mode A (False bottom-out)*: Support-arm counter-motion cancels active-arm world velocity, fooling a world-frame stall detector into stopping millimeters short of seating.
  - *Failure mode B (Fragile depth boundaries)*: Empirical lateral subtraction terms (e.g., `depth - c * lat`) accumulate several millimeters of error across postures, turning phase transitions into brittle thresholds.
  - *Failure mode C (Reverse-shear unload)*: Retreating toward a fixed static-frame anchor while the workpiece rebounds induces opposite lateral shear and bending torque that pry a seated part back out.
- **Zero-privileged structural remedy**: Reconstruct workpiece motion from **onboard proprioception** (e.g., support-arm FK from live joint encoders + clamp stroke + active-arm contact frame) and express insertion depth, stall velocity, and unload trajectories in the **target-relative frame**:
  $$\Delta p_{\text{rel}}(t) = T_{\text{support}}(t)^{-1} p_{\text{active}}(t) - T_{\text{support}}(0)^{-1} p_{\text{active}}(0)$$
  This decouples active-arm phase logic from support-arm stabilization using strictly onboard sensors.

### Gate 2 — Saturation & Constraint Audit (Always First)

Before hypothesizing about friction, contact stiffness, or admittance gains on **any** control stall, jam, or precision shortfall, print and verify:

1. **Per-joint limit margins (`min(|q_limit - q|)`)** for *all* active and support arms — never rely solely on scalar tracking error (`|q_ref - q_meas|`) or joint velocity norms, which hide a single saturated joint pinned against its hard stop.
2. **Servo-lead & torque/force saturation** — check whether `q_ref - q_meas` is hitting reference clamps, velocity caps, or actuator force/torque limits.
3. **Secondary mechanism stops** — check gripper jaw stops, clamp axial/radial travel limits, and workspace ceilings/floors.
4. **Active contact decomposition** — inspect which bodies/geoms are actually in contact and decompose normal vs. tangential forces (e.g., distinguishing intended bore seating from unintended finger-tip or housing collision).

### Gate 3 — First-Principles Physics vs. Heuristic Threshold Fitting

Every proposed controller change must pass the **One-Sentence Principle Test**:

> *Can I state why this change works as a general physical, geometric, or control-theoretic law that transfers to unseen objects and robots?*

| Passes (First-Principles Mechanism) | Fails (Heuristic Threshold Fitting) |
| --- | --- |
| Friction-cone linearization: when static friction $\mu > \tan(\alpha)$ locks a chamfer of half-angle $\alpha$, zero-mean torsional micro-dither redirects slip tangentially so effective radial friction drops below $\tan(\alpha)$. | Nudging a settle timer (`0.45 s -> 0.65 s`) to wait out a stalled joint. |
| Tactile sidewall confinement: encountering significant lateral force/bending moment during a supposedly free-air lift/step proves the peg is already inside a bore, triggering immediate transition to coaxial seating. | Shifting a fragile scalar depth cutoff back and forth (`22 mm <-> 26 mm`) to dodge one plug's keyway. |
| Command-side joint-limit clamping on every adapter motion/hold path so measured deflection past a nominal limit never causes API rejection. | Tuning a support-arm gain (`0.08 -> 0.15 -> 0.08`) while leaving active/support coordinate frames coupled. |

If a change only fits one failing seed and fails the One-Sentence Principle Test, **do not merge it**; dig one layer deeper for the missing physical variable.

### Gate 4 — Anti-Coupling & Regression Matrix Discipline

- **The "Fix A, Break B" Stop Rule**: The *first* time a change improves Scenario A while degrading Scenario B, **halt scalar tuning immediately**. That regression is proof of structural coupling between state variables or controllers. Return to the kinematics/dynamics equations and decouple the mechanism.
- **Minimal Representative Regression Matrix**: Never declare a low-level control change verified from a single case. Every control edit must pass:
  1. All static architecture & hygiene gates (`check_architecture_deps.py`, `check_module_hygiene.py`).
  2. Full deterministic unit test suite (`pytest tests -q`), including a new unit test capturing the physical invariant just introduced.
  3. A multi-case physics matrix covering nominal alignment, realistic visual-grounding offset, contrasting mechanism geometries (e.g., tight unkeyed chamfer, keyed/slotted, high-friction detent), and pre-engaged start states.

---

## 3. Staged Diagnostic Workflow

1. **Reproduce cheaply first**: Isolate deterministic skill failures on headless/offline pre-contact states (seconds) before burning full closed-loop VLM episodes (minutes).
2. **Inspect the full causal chain**: For VLM episodes, inspect the *entire* sequence of proposals leading to failure — including rejected batches, frame-epoch resets, and grasp posture — rather than only the final failed skill call.
3. **Respect host resource budgets**: Bound offline physics diagnostic concurrency and thread pools (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) so diagnostics never starve live simulators or exhaust host RAM.
4. **Verify end-to-end under authentic conditions**: Never disable rendering, drop camera views, or inject privileged shortcuts to make an online evaluation pass.

---

## 4. Living Anti-Patterns & Illustrative Cases Ledger

> Append concise, generalizable lessons here as new failure modes are solved. Keep each entry to *Symptom -> Physical Root Cause -> General Principle -> Anti-Pattern to Avoid*.

### Case 01 — High-Friction Chamfer Self-Locking ($\mu > \tan\alpha$)
- **Symptom**: A tight-clearance cylindrical peg lands on a $45^\circ$ chamfer within capture radius yet refuses to slide radially into the bore under straight axial pressing.
- **Physical Root Cause**: Surface friction $\mu = 1.2 > \tan(45^\circ) = 1.0$ makes pure axial loading statically self-locking on a $45^\circ$ cone.
- **General Principle**: Apply small zero-mean axial torsional dither during compliant chamfer contact to turn relative slip velocity tangential, lowering effective radial friction well below $\tan(\alpha)$ without inducing lateral impulse.
- **Anti-Pattern**: Increasing axial slam force or shrinking peck spacing indefinitely while leaving the friction cone self-locked.

### Case 02 — Pre-Entered Bore Misclassified as Rim Contact
- **Symptom**: After a force-guarded approach already guides a peg partway into a bore (stopping at an internal keyway or detent), the insertion skill begins lateral peck-spiral searching and rams the bore sidewall with high force/torque.
- **Physical Root Cause**: Assuming every insertion starts above the bore mouth whenever absolute height exceeds a fixed table offset.
- **General Principle**: Treat unexpected lateral force or bending moment during a free-air lift/lateral-step phase as a pure tactile proof of bore confinement (`entered_bore = True`), transitioning immediately to coaxial seating with yaw-sweep fallback.
- **Anti-Pattern**: Relying solely on a static `table_z` height threshold that fails across different grasp depths or compliant/floating frames.

### Case 03 — World-Frame Stall Detection Coupled with Support-Arm Motion
- **Symptom**: Increasing support-arm counter-pitch compensation keeps the active arm away from joint limits on one task, but causes another task to stop several millimeters early with false bottom-out.
- **Physical Root Cause**: Stall detection measured active-arm velocity in the static launch frame; support-arm lift canceled downward world velocity while real insertion was still progressing.
- **General Principle**: Compute insertion progress and arrest velocity in the target-relative frame derived from onboard support-arm proprioception.
- **Anti-Pattern**: Iteratively trading off support-arm gain against active-arm stall timers while both remain in a static frame.

### Case 04 — Joint-Limit Saturation Masked by Scalar Error Norms
- **Symptom**: Insertion stalls ~0.5–1.0 mm short of full seating despite normal axial load and near-zero bending torque; subsequent gripper opening throws a joint-limit validation error.
- **Physical Root Cause**: A single joint (e.g., elbow) reached its physical $\pm\pi$ hard stop while compliance pushed the workpiece far out of the dexterous workspace; measured deflection slightly exceeded nominal bounds on the next command.
- **General Principle**: Always log per-joint limit margins first, preserve workspace headroom via decoupled support-arm coordination, and clamp measured joint readbacks to valid model bounds on every adapter hold/gripper command path.
- **Anti-Pattern**: Tuning settle hold duration or unload ramp ratios without checking individual joint margins.

### Case 05 — Rebound-Chasing Unload Prying Seated Parts Out
- **Symptom**: A part reaches $< 0.2\text{ mm}$ gap under seating load, then pulls back out by $0.3\text{–}0.5\text{ mm}$ during wrench unload or gripper release.
- **Physical Root Cause**: Chasing live `q_meas` during elastic target rebound, or unloading asymmetrically across a saturated joint, creates negative lateral shear and bending torque on the grasped flange.
- **General Principle**: Ramp stored servo preload smoothly along a fixed/target-relative anchor without chasing elastic rebound, and avoid post-ramp `q_meas` chasing on compliant supports.
- **Anti-Pattern**: Leaving large residual preload un-ramped before gripper open (which merely shifts the identical snap impulse into `actuate_gripper`).

### Case 06 — Silent Step Omission After Rejected Batched Action
- **Symptom**: An object tilts severely during extraction and slips out during insertion, appearing at first glance like a control failure.
- **Physical Root Cause**: The VLM attempted to chain a contact skill (`alignment_move`) with `gripper close`, received a batch-rejection error, and on retry omitted the descent step—closing high on the object's top edge.
- **General Principle**: Inspect the complete executor proposal/rejection history and grasp posture before debugging downstream insertion control.
- **Anti-Pattern**: Retuning extraction or insertion force limits to compensate for an upstream off-center/high grasp.
