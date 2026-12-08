# SpaceMind Engineering & Debugging Rules

SpaceMind is a layered (`L0–L6`) embodied VLM reasoning and deterministic contact-control framework supporting multiple robots and simulators (`adapters/`). These rules apply to all human contributors and coding agents.

## 1. Non-Negotiable Architecture Invariants

- **Strict L0–L6 Unidirectional DAG**: Respect layer boundaries (`src/contracts` -> `src/kinematics` -> `src/skills` -> `src/vlm|prompts` -> `src/core` -> `adapters` -> `evals|web|tools|training`). Never import simulator/hardware SDKs or adapter internals into `L0–L4`.
- **Zero Privileged Online Information**: Online policies, skills, and prompts may only consume onboard sensors (cameras, depth, joint encoders, wrist force/torque, gripper/clamp readings) and public task/profile metadata. Ground-truth poses, simulator scores, and task milestones belong strictly offline inside `RobotAdapter.collect_evaluation()`.
- **Zero Task or Scene Hardcoding**: Never add `if task == ...`, object-name branches, or hardcoded fixture coordinates inside generic `L2` skills, `L4` core agent logic, or base prompts. Express behavior through general physical, geometric, and kinematic laws.
- **Single Source of Truth**: Keep contracts in `L0`, universal principles in `docs/`, and on-demand execution checklists in `.agents/skills/`. Do not duplicate rules across multiple files.

## 2. Four Mandatory Control & Debugging Gates

Before modifying control, perception, or agent code to fix a failure, explicitly answer all four gates:

1. **Regression & Coupling Gate ("Fix A, Break B")**: *Is this an isolated fix, or did it degrade another verified case?* If a change fixes one scenario while breaking another, **stop tuning scalar thresholds immediately** — two variables or subsystems are structurally coupled and must be decoupled at the equation/architecture level.
2. **Reference Frame Gate (World vs. Target-Relative)**: *Are displacement, depth, stall, and unload measured in a static/world frame or relative to the workpiece?* Whenever a target floats, deflects, or is held by a second arm/compliant fixture, world-frame motion misclassifies progress and induces reverse-shear prying during unload. Reconstruct target-relative motion from onboard proprioception.
3. **Saturation & Constraint Gate (Check First)**: *Is any joint, actuator, or mechanical stop saturated?* On every control stall or failure, inspect per-joint limit margins across all arms, joint-servo lead/effort saturation, actuator force/torque ceilings, and active contact pairs **before** hypothesizing about friction or gains.
4. **First-Principles Gate**: *Can this change be explained in one physical, kinematic, or control-theoretic sentence, or is it fitting a number to one episode?* Keep principle-driven mechanisms (e.g., friction-cone linearization, tactile sidewall confinement, relative-frame kinematics); reject ad hoc timer/threshold nudging.

## 3. Required Verification Gates

Run all three automated repository checks before completing any code change:

```bash
python scripts/check_architecture_deps.py
python scripts/check_module_hygiene.py
python -m pytest tests -q
```

For control or physics changes, also validate on a multi-case regression matrix (nominal + perturbed offsets + contrasting mechanism types), never on a single failing seed alone.

## 4. Reference Guides & On-Demand Skills

- [Architecture Overview](docs/architecture.md) — L0–L6 layers, adapters, and the 5 generic mechanism skills.
- [Control & System Debugging Principles](docs/debugging_principles.md) — Living guide covering failure-layer triage, the four gates, diagnostic hygiene, and distilled physical lessons.
- [Embodiment & Task Onboarding Guide](docs/onboarding_guide.md) — Living guide for integrating new robots/simulators and onboarding new manipulation tasks/mechanisms.
- On-demand agent SOPs (progressive disclosure):
  - `.agents/skills/debug-control/SKILL.md` — Step-by-step workflow for diagnosing and fixing control, physics, perception, or closed-loop failures.
  - `.agents/skills/onboard-embodiment-task/SKILL.md` — Step-by-step workflow for adding a new `RobotAdapter` backend or onboarding a new task/mechanism.
