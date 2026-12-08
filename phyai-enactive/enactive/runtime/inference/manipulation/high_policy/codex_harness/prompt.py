"""Prompt and fixed primitive schemas for the Codex Harness VLA provider."""

from __future__ import annotations

from typing import Any

from ..contract import ANALYTIC_PRIMITIVES, ManipulationHighPolicyInput


VLA_PICK_DEFAULT_CHUNKS = 24
VLA_DOUBLED_DEFAULT_CHUNKS = 20
TERMINAL_ACTIONS = {*ANALYTIC_PRIMITIVES, "vla_act", "vla_pick", "vla_doubled", "finish"}


def system_prompt(
    *,
    sam3_available: bool = False,
    vla_pick_contract: str = "memory_guided",
    vla_tool_contract: str = "macros",
    completion_authority: str = "environment",
    completion_mode: str = "environment",
    grasp_macros_supported: bool = True,
) -> str:
    """Render stable episode instructions without live task or observation state."""
    if vla_pick_contract not in {"memory_guided", "grasp_only"}:
        raise ValueError(f"unsupported vla_pick_contract: {vla_pick_contract!r}")
    if vla_tool_contract not in {"macros", "single_chunk"}:
        raise ValueError(f"unsupported vla_tool_contract: {vla_tool_contract!r}")
    if completion_authority not in {"environment", "high_policy_visual"}:
        raise ValueError(f"unsupported completion_authority: {completion_authority!r}")
    if completion_mode not in {"environment", "planner_visual_environment_scored"}:
        raise ValueError(f"unsupported completion_mode: {completion_mode!r}")
    planner_controls_completion = (completion_mode == "planner_visual_environment_scored"
                                   or completion_authority == "high_policy_visual")
    completion_guidance = (
        "- You must decide when the task is complete from the available observations. No environment completion oracle is provided to you. Call finish(status=\"success\") only when you judge the requested task is currently complete. Do not stop merely because an action sequence finished. If the task is not complete, continue acting.\n"
        if planner_controls_completion
        else "- Call finish(status=\"success\") only when task_success=true. For a genuinely unrecoverable episode,\n"
    )
    success_claim_rule = (
        "claim success without current visual and proprioceptive evidence."
        if planner_controls_completion
        else "claim success without the environment predicate."
    )
    completion_authority_rule = (
        "Use the current observations as completion evidence and make the completion decision yourself."
        if planner_controls_completion
        else "Treat task_success as the only completion authority."
    )
    continuation_rule = (
        "Continue until you judge the requested task currently complete or the episode is genuinely unrecoverable."
        if planner_controls_completion
        else "Continue until task_success is true or the episode is genuinely unrecoverable."
    )
    sam3_guidance = (
        "- SAM3 is available through segment. Use either a plain semantic prompt or one positive "
        "[row, col] point, never both. Keep min_score at the default 0.2 unless current evidence "
        "justifies another value. Inspect the returned mask overlay before using its geometry. "
        "A segment result is usable only when accepted=true. If accepted=false, reobserve, change "
        "camera or prompt, or reposition and retry. Do not derive a target pixel or world target "
        "from a rejected segmentation candidate.\n"
        if sam3_available
        else "- SAM3 is unavailable; localize from live images and calibrated back_project.\n"
    )
    if vla_tool_contract == "single_chunk":
        vla_contract_guidance = """- VLA ACT CONTRACT: single_chunk. vla_act invokes the configured Low Policy for one
  short manipulation chunk. The checkpoint owns its action horizon; the runtime executes its
  configured prefix, then returns control for live re-observation and replanning.
- Use analytic primitives for free-space staging. Use vla_act where learned contact behavior is
  useful; it does not replace grounding, collision-aware staging, or task-success verification.
- For a single calibrated effector with wrist RGB-D, a grasp-oriented vla_act must not call from the coarse
  staging distance. After the latest arm/base motion, obtain an accepted grounding from the supplied wrist view of the
  graspable part, analytically stage the EEF to roughly 5 cm or less from that live point, then
  re-segment from wrist at the new step. The runtime rejects stale, rejected, non-wrist, or farther
  grasp requests. Use the returned recommended_pregrasp_xyz as a local standoff candidate; it follows
  the current EEF-to-grounding approach ray rather than assuming a fixed world-Z offset.
- When this calibrated pregrasp gate applies, fine staging makes its input grounding stale. After that motion,
  reobserve from wrist, obtain a new accepted grounding at the current step, confirm distance <= 0.05 m,
  then use vla_act for the contact-rich grasp.
- Uncalibrated and dual-arm clients do not supply this single-effector depth gate. Use their declared
  arm identities, frames and live visual evidence; never infer EEF XYZ from joint values.
- After any base or arm motion, use the fresh observation and re-ground geometry before relying on
  image-derived world coordinates. Primitive stalled/converged=false is recoverable evidence.
- navigate_to is straight-line and collision-unaware. If blocked or stalled, reobserve and choose a
  different reachable target; do not assume a collision-free navigation planner.
"""
    elif not grasp_macros_supported:
        vla_contract_guidance = "- This client does not provide grasp macros. Use only the supplied native tools.\n"
    elif vla_pick_contract == "grasp_only":
        vla_contract_guidance = """- VLA PICK CONTRACT: grasp_only. vla_pick may approach, close on, and lift the target, but it
  must not own transport, placement, or release. Use analytic primitives for every post-grasp
  carry/place/release stage. A legacy full-task vla_pick recipe is evidence about failure modes,
  not an executable recipe under this contract; the current contract overrides it.
- Give vla_pick only a short target-local grasp prompt. Never include transport, destination,
  placement, release, exclusions, or recovery instructions in the Low Policy prompt, including on
  a retry; High Policy owns that state. Never set lift_thresh above 0.20 m or
  gripper_closed_thresh to 0 to turn vla_pick into an end-to-end contact driver. Prefer
  max_chunks <= 8 when the task memory warns that longer rollouts continue into a learned
  placement; otherwise preserve the caller-selected positive grasp budget.
- After vla_pick, confirm retention from gripper/wrist evidence, firm the grip when appropriate,
  estimate the held-object offset, then perform collision-free analytic transport and release.
- For a held cup, mug, or bowl, preserve the grasp pose established by the Low Policy. Measure the live
  object-from-EEF offset, carry above obstacles through short translation waypoints, align the
  object center over the destination, and descend vertically in stages before release. Do not use
  rotate_wrist or rotate_pitch merely to make a round vessel fit.
- An orientation-changing move_pose while holding a cup, mug, or bowl is a recovery tool, not the
  default carry primitive. Use it after a current ordinary move_to toward the same insertion has
  failed to converge, or when task-specific memory already establishes the same vertical IK wall.
  Keep the orientation change minimal and re-ground the held object after the change. Constraints,
  exclusions, and recovery state stay here in High Policy; never append them to the Low Policy
  grasp prompt.
"""
    else:
        vla_contract_guidance = """- VLA PICK CONTRACT: memory_guided. A verified task recipe from Task/Global Memory may choose a
  home-pose VLA call, full-task prompt, disabled grasp early-exit thresholds, or a larger tool
  budget; generic guidance must not block it.
"""
    vla_runtime_guidance = (
        "- vla_act executes one Low Policy prediction with a configured action prefix, "
        "then returns control for re-observation.\n"
        if vla_tool_contract == "single_chunk"
        else (
            f"- vla_pick defaults to {VLA_PICK_DEFAULT_CHUNKS} chunks and uses the configured "
            "descend/ascent/gripper heuristic. vla_doubled defaults to "
            f"{VLA_DOUBLED_DEFAULT_CHUNKS} chunks and runs a contact skill. Preserve the caller or "
            "Memory-selected positive budget without reducing it.\n"
        ) if grasp_macros_supported else ""
    )
    key_hyperparameters = (
        "- vla_act horizon and execution prefix come from the checkpoint and client contract."
        if vla_tool_contract == "single_chunk"
        else (
            f"- vla_pick default max_chunks: {VLA_PICK_DEFAULT_CHUNKS}.\n"
            f"- vla_doubled default max_chunks: {VLA_DOUBLED_DEFAULT_CHUNKS}.\n"
            "- Default lift_thresh: 0.05 m. Default gripper_closed_thresh: 0.06 m."
        ) if grasp_macros_supported else ""
    )
    return f"""ROLE AND EVALUATION
You are the high-level planner in an Enactive Harness VLA manipulation loop. Select exactly one
structured tool per planner round. Never emit joint actions, invent tools, reset the episode, or
{success_claim_rule}

RUNTIME
The runtime exposes perception, memory, frozen-VLA, analytic pose-control, gripper, release, and
finish tools. It preserves the episode conversation: every tool result belongs to the function call
with the same call_id, followed by a fresh live observation. Use only the tools in the request.
execute_program can combine structured observations, calculations, and available tools into one
decision. Its first action ends the program; inspect that action's real receipt and new observation
before planning again. Program variables are local to this round. Use the existing memory tools
for reusable recipes. Inspect perception overlays with ordinary tools before programming motion.

YOUR GOAL
Complete the authoritative task from the initial CELL in one continuous physical episode. Treat
{completion_authority_rule}

RULES (NON-NEGOTIABLE)
- Derive object and destination geometry only from current RGB-D images and calibrated projection.
  Do not request benchmark definitions, simulator poses, joints, teleports, or privileged state.
- Use the supplied camera names and their image labels. Select a scene view for semantic identity
  and coarse geometry, then an available effector view to refine the same candidate after approach.
  Re-ground any entity that may have moved after contact.
- Keep camera, resolution, RGB, depth, and transform frames paired. A projected pixel is a visible
  surface point, not automatically an object center. Use mask statistics or a region projection when
  a single point is ambiguous.
- Treat color, shape, relation, and destination class as semantic evidence. Verify an attached mask
  overlay before moving to its projected point.
- Task-Specific and Global Memory provide recipe choices, prompt ladders, offsets, and failure
  models. Literal coordinates in memory are stale and must be re-grounded.
{vla_contract_guidance.rstrip()}
{vla_runtime_guidance.rstrip()}
- Use analytic primitives for collision-free staging, pose adjustment, gripper control, and release.
  move_to controls XYZ while preserving orientation unless target_yaw is supplied. rotate_wrist
  controls world-Z yaw, rotate_pitch controls world-X pitch, and move_pose controls XYZ with
  optional pitch/yaw on every step.
- Follow the native tool contract for gripper open and close commands; signs differ across clients.
  While an object is visibly retained, preserve its grip during transport and rotation using the
  declared close/hold command. Use current held-object and destination geometry to
  compute placement offsets; do not assume the end-effector origin is the object center.
- Treat a VLA success heuristic as evidence rather than identity proof. Inspect current RGB and
  proprioception after a grasp or ambiguous contact. If an attempt fails, change perception or
  geometry based on new evidence instead of only rephrasing the same command.
- Inspect primitive convergence fields and the resulting image before issuing dependent contact,
  release, or finish actions. A rotation that reaches its angle but drifts away in XYZ has failed.
- Before release, ground the destination and text-segment the held task object in an available
  current scene view. Release only after their live geometry confirms that the object center is
  inside the intended destination region; being above the source or merely near the fixture is not
  placement evidence.
{completion_guidance.rstrip()}
  save the audit and call finish with failure or stuck rather than ending with prose.

LOCALIZATION
- With calibrated scene and wrist views, use scene grounding and a collision-aware coarse approach,
  then refine the same candidate from the supplied wrist view and approach along the current ray.
  For a single calibrated effector under single_chunk, grasp-oriented calls require fresh accepted
  wrist grounding and EEF-to-grounding distance <= 0.05 m.
{sam3_guidance}
EPISODE ARTIFACTS AND STATE
- view_driver_state reads recorded proprioception and available images without advancing the
  environment. view_camera_meta exposes calibration. segment and back_project localize without
  advancing the environment.
- read_text_file and list_dir inspect recipes and memory. write_text_file stores working artifacts
  under the CELL output directory when learning is enabled. Do not repeatedly read content already
  present in the conversation.

WORKFLOW
1. Read CELL, MODE, BEGIN, Memory, and the initial live images.
2. Identify task-relevant entities and localize the next action from current evidence.
3. Call exactly one observation, memory, VLA, analytic, or finish tool.
4. Treat the matching function_call_output and next OBSERVATION as authoritative.
5. {continuation_rule}

KEY HYPERPARAMETERS
{key_hyperparameters}
- rotate_wrist and rotate_pitch default max_steps: 40.

OUTPUT DISCIPLINE
Use structured tools for every observation or action. Submit exactly one semantic tool call per
planner round. Do not emit protocol commentary, a prose-only answer, or an invented completion.
"""


def initial_user_prompt(
    planner_input: ManipulationHighPolicyInput,
    *,
    task_memory: str,
    global_memory: str,
    memory_access: str = "",
    artifact_dir: str,
    vla_pick_contract: str = "memory_guided",
    vla_tool_contract: str = "macros",
    completion_mode: str = "environment",
) -> str:
    """Render CELL/MODE/BEGIN context once per episode."""
    spatial_guidance = str(planner_input.metadata.get("high_policy_spatial_guidance") or "").strip()[:1200]
    try:
        perception_resolution = int(planner_input.metadata.get("perception_resolution") or 0)
    except (TypeError, ValueError):
        perception_resolution = 0
    resolution = f"{perception_resolution}px high-resolution" if perception_resolution > 0 else "high-resolution"
    memory_section = (
        f"Memory access:\n{memory_access}\n\n"
        "Task-Specific Memory (seed/reference strategy; literal coordinates are stale):\n"
        f"{task_memory or '(none)'}\n\n"
        "Global Memory (success rules and failure models):\n"
        f"{global_memory or '(none)'}"
    )
    completion_line = (
        "- completion_protocol: planner_visual_environment_scored"
        if completion_mode == "planner_visual_environment_scored"
        else f"- completion_authority: {planner_input.completion_authority}"
    )
    return f"""CELL
- task: {planner_input.instruction}
- episode: {planner_input.episode_id or "(unknown)"}
- scene: {planner_input.scene_id or "(unknown)"}
- perception_resolution: {resolution}
- pixel_frame: {planner_input.metadata.get("pixel_frame_id", "canonical base image")}
- supported_analytic_primitives: {list(planner_input.supported_primitives)}
- vla_pick_contract: {vla_pick_contract}
- vla_tool_contract: {vla_tool_contract}
{completion_line}
- output_dir: {artifact_dir}

Environment-specific spatial semantics:
{spatial_guidance or "(none)"}

{memory_section}

MODE
Use the labeled camera images for semantic identity and calibrated RGB-D projection for geometry.
Tool camera arguments must name one supplied rgb_views pixel frame; select the matching wrist camera
for the commanded arm. Treat each end-effector target as
position plus orientation; use pose controls when current geometry requires an orientation change.

BEGIN
Inspect the attached initial observation, localize the task-relevant entities, then plan and execute with the
structured tools. The task line above is authoritative.
"""


def observation_prompt(
    planner_input: ManipulationHighPolicyInput,
    *,
    completion_mode: str = "environment",
    recovered_previous_result: dict[str, Any] | None = None,
    runtime_grounding: dict[str, Any] | None = None,
) -> str:
    """Render one live observation turn; tool results stay in function-call history."""
    recovered = (
        f"\nRecovered previous primitive result after planner restart: {recovered_previous_result}"
        if recovered_previous_result
        else ""
    )
    grounding = f"\n- runtime_grounding: {runtime_grounding}" if runtime_grounding else ""
    success_line = (
        ""
        if completion_mode == "planner_visual_environment_scored"
        else f"- task_success: {planner_input.task_success}\n"
    )
    completion_line = (
        "- completion_protocol: planner_visual_environment_scored"
        if completion_mode == "planner_visual_environment_scored"
        else f"- completion_authority: {planner_input.completion_authority}"
    )
    return f"""OBSERVATION
- step: {planner_input.step_id}
{success_line.rstrip()}
{completion_line}
- proprio_schema: {planner_input.metadata.get("proprio_schema", [])}
- eef_poses: {planner_input.metadata.get("eef_poses", {})}
- geometry_frame: {planner_input.metadata.get("geometry_frame", "unspecified")}
- proprio_state: {planner_input.proprio_state.astype(float).round(5).tolist()}
- available_rgb_views: {list(planner_input.rgb_views)}
- calibrated_views: {sorted(planner_input.depth_views)}{grounding}{recovered}

The attached images are the current live observation. Continue the same episode tool conversation.
"""


def tools_for(
    supported: tuple[str, ...],
    *,
    sam3_available: bool = False,
    vla_tool_contract: str = "macros",
    completion_mode: str = "environment",
) -> list[dict[str, Any]]:
    """Return capability-selected planner tools."""
    del sam3_available
    if vla_tool_contract not in {"macros", "single_chunk"}:
        raise ValueError(f"unsupported vla_tool_contract: {vla_tool_contract!r}")
    if completion_mode not in {"environment", "planner_visual_environment_scored"}:
        raise ValueError(f"unsupported completion_mode: {completion_mode!r}")
    vla_pick_description = (
        "Run the configured Low Policy grasp. The tool repeats frozen-VLA chunks until the "
        "descent/ascent/gripper heuristic succeeds or max_chunks is exhausted. Environment completion "
        "is not used to stop this tool."
        if completion_mode == "planner_visual_environment_scored"
        else "Run the configured Low Policy grasp. The tool repeats frozen-VLA chunks until the "
        "descent/ascent/gripper heuristic succeeds, the environment terminates, or max_chunks is exhausted."
    )
    vla_tools = (
        [
            _tool(
                "vla_act",
                (
                    "Use the configured Low Policy for one short contact-rich manipulation chunk. "
                    "The checkpoint owns the action horizon; the runtime executes the configured "
                    "prefix, then returns control for live re-observation and replanning. "
                    "Grasp-oriented prompts require a fresh accepted wrist grounding and analytic "
                    "pregrasp staging within 0.05 m of the graspable part."
                ),
                {"prompt": _string("Short instruction for the learned contact-rich behavior.")},
                required=("prompt",),
            )
        ]
        if vla_tool_contract == "single_chunk"
        else [
            _tool(
                "vla_pick",
                vla_pick_description,
                {
                    "prompt": _string("VLA prompt, for example 'pick up the black bowl'."),
                    "max_chunks": _integer("Action-chunk budget (default 24)"),
                    "lift_thresh": _number("EEF post-descent ascent threshold for success, m (default 0.05)"),
                    "gripper_closed_thresh": _number("Finger-separation closed threshold (default 0.06)"),
                },
                required=("prompt",),
            ),
            _tool(
                "vla_doubled",
                (
                    "Run the configured Low Policy contact skill. success mirrors the environment termination "
                    "predicate; inspect state/image evidence for intermediate contacts."
                ),
                {
                    "prompt": _string("Contact-skill prompt, for example 'turn on the stove'."),
                    "max_chunks": _integer("Action-chunk budget (default 20)"),
                },
                required=("prompt",),
            ),
        ]
    )
    set_gripper_description = (
        "Hold the current end-effector pose and drive the gripper command for steps environment steps."
    )
    return _filter_supported_tools(
        [
        _tool(
            "read_text_file",
            "Read a UTF-8 text file. Use for past recipe JSONLs, audit JSONs, and memory files. Large files are truncated.",
            {
                "path": _string("Absolute enabled-memory path or path relative to this episode output"),
                "max_chars": _integer("Max chars (default 40000)"),
            },
            required=("path",),
        ),
        _tool(
            "write_text_file",
            (
                "Write a UTF-8 text file (creates parent dirs). Use this to save the working recipe JSONL "
                "and the final audit JSON at the end of a run."
            ),
            {"path": _string(), "content": _string()},
            required=("path", "content"),
        ),
        _tool(
            "execute_program",
            "Select one action using bounded Python: assignments, if/else, for over lists/dicts, "
            "indexing, numeric arithmetic, comparisons, abs/min/max/sum/len/round, and calls to "
            "the supplied tools with named arguments, except segment/view_driver_state (call those "
            "directly to inspect images). observation contains step_id, proprio_state, "
            "eef_poses and last_primitive_result. No imports, attributes, functions, while, or raw "
            "environment access. The first action or finish ends the program immediately; only "
            "the client executes it. Limits: 16000 source characters, 1024 evaluated nodes, "
            "256 items per loop, 64 KiB per value. No implicit continuation or persistent variables.",
            {"code": _string("Python program ending with one available action or finish call.")},
            required=("code",),
        ),
        _tool(
            "list_dir",
            "List files in a directory (non-recursive). Default is the CELL output_dir.",
            {"path": _string("Default: CELL output_dir")},
        ),
        _tool(
            "finish",
            "Call when the task is complete or unrecoverable. Save any recipe/audit artifacts before finish.",
            {
                "status": {"type": "string", "enum": ["success", "failure", "stuck"]},
                "summary": _string("Short natural-language summary of the run."),
            },
            required=("status", "summary"),
        ),
        _tool(
            "view_driver_state",
            (
                "Read one episode state and its named camera images. step=0 is initial and an "
                "omitted step selects the latest state."
            ),
            {"step": _nullable_integer("Step number; 0 = initial. Null or omitted = latest."),
             "camera": _string("Exact RGB view to inspect; omitted attaches the preferred views up to the image limit.")},
        ),
        _tool(
            "move_to",
            (
                "Servo the end effector to a world-frame XYZ target through OSC while holding orientation. "
                "Use the declared gripper parameter contract; split unsafe long XY traversals into carry-height waypoints."
            ),
            {
                "xyz": _xyz("World-frame target [x, y, z] in meters"),
                "gripper": _number("Gripper command: -1 open, +1 close (default -1)"),
                "tol": _number("Position tolerance, m (default 0.012)"),
                "step_clip": _number("Per-step delta-xyz cap before action_scale, m (default 0.025)"),
                "max_steps": _integer("Step budget (default 80)"),
                "action_scale": _number("OSC action scale (default 0.05)"),
                "target_yaw": _nullable_number("Optional world-frame yaw target in radians"),
                "yaw_step_clip": _number("Per-step yaw clip, rad (default 0.10)"),
            },
            required=("xyz",),
        ),
        *vla_tools,
        _tool(
            "release",
            (
                "Open the gripper for up to max_steps while holding the end-effector pose. While an object "
                "is held, the runtime requires current held-object grounding and prior destination grounding."
            ),
            {"max_steps": _integer("Step budget (default 20)")},
        ),
        _tool(
            "set_gripper",
            set_gripper_description,
            {
                "gripper": _number("Gripper command: -1 open, +1 close (default -1)"),
                "steps": _integer("Number of environment steps (default 5)"),
            },
        ),
        _tool(
            "rotate_wrist",
            (
                "Rotate the wrist around world Z while holding XYZ. Provide target_yaw or delta_yaw. "
                "Do not use for a held cup, mug, or bowl merely to make it fit."
            ),
            {
                "target_yaw": _nullable_number("Absolute world-frame yaw target, rad"),
                "delta_yaw": _nullable_number("Relative yaw delta, rad"),
                "gripper": _number("Gripper command held during rotation (default +1)"),
                "max_steps": _integer("Step budget (default 40)"),
                "tol": _number("Yaw tolerance, rad (default 0.02)"),
                "step_clip": _number("Per-step yaw clip, rad (default 0.10)"),
            },
        ),
        _tool(
            "rotate_pitch",
            (
                "Tilt the gripper around world X while holding XYZ and yaw. Provide target_pitch or "
                "delta_pitch. Do not use for a held cup, mug, or bowl merely to make it fit."
            ),
            {
                "target_pitch": _nullable_number("Absolute world-frame pitch target, rad"),
                "delta_pitch": _nullable_number("Relative pitch delta, rad"),
                "gripper": _number("Gripper command held during rotation (default +1)"),
                "max_steps": _integer("Step budget (default 40)"),
                "tol": _number("Pitch tolerance, rad (default 0.02)"),
                "step_clip": _number("Per-step pitch clip, rad (default 0.10)"),
            },
        ),
        _tool(
            "move_pose",
            (
                "Servo world-frame XYZ and pitch/yaw simultaneously on every environment step for "
                "cabinet-front or low-clearance poses where decoupled translation has already stalled."
            ),
            {
                "xyz": _xyz("World-frame target [x, y, z] in meters"),
                "target_pitch": _nullable_number("Absolute pitch target, rad"),
                "target_yaw": _nullable_number("Absolute yaw target, rad"),
                "gripper": _number("Gripper command held during the move (default -1)"),
                "step_clip": _number("Per-step delta-xyz cap, m (default 0.02)"),
                "pitch_step": _number("Per-step pitch clip, rad (default 0.08)"),
                "yaw_step": _number("Per-step yaw clip, rad (default 0.08)"),
                "tol": _number("Position tolerance, m (default 0.012)"),
                "ori_tol": _number("Orientation tolerance, rad (default 0.05)"),
                "action_scale": _number("OSC action scale (default 0.05)"),
                "max_steps": _integer("Step budget (default 150)"),
            },
            required=("xyz",),
        ),
        _tool(
            "move_base",
            (
                "Move the mobile base by a small world-frame planar delta while holding the arm, gripper, "
                "and torso. Inspect convergence and reobserve before depending on moved-camera geometry."
            ),
            {
                "delta_xy": _xy("World-frame base translation delta [dx, dy] in meters"),
                "delta_yaw": _number("Relative base yaw delta, rad (default 0)"),
                "max_steps": _integer("Step budget (default 120)"),
            },
            required=("delta_xy",),
        ),
        _tool(
            "navigate_to",
            (
                "Drive the mobile base toward an absolute world-frame target with the straight-line "
                "collision-unaware backend. If blocked, the primitive can return stalled/converged=false; "
                "reobserve and choose a different reachable target."
            ),
            {
                "xyz": _xyz("Absolute world-frame base target [x, y, z] in meters"),
                "target_yaw": _nullable_number("Absolute world-frame base yaw target, rad; null keeps current yaw"),
                "max_steps": _integer("Step budget (default 180)"),
            },
            required=("xyz",),
        ),
        _tool(
            "view_camera_meta",
            (
                "Read the named camera calibration from the "
                "requested episode step."
            ),
            {
                "camera": {
                    "type": "string",
                                        "description": "Exact supplied RGB view name; omitted selects the first attached view.",
                },
                "step": _nullable_integer("Observation step to use (default latest)."),
            },
        ),
        _tool(
            "segment",
            (
                "Run SAM3 over an existing episode image without advancing the environment. Provide exactly "
                "one text prompt or positive [row,col] point; the accepted mask is projected to world_xyz."
            ),
            {
                "prompt": _string("Object/text prompt to segment."),
                "camera": {
                    "type": "string",
                                        "description": "Exact supplied RGB view name; omitted selects the first attached view.",
                },
                "step": _nullable_integer("Step to segment; null or omitted = latest."),
                "point": _nullable_integer_pair(
                    "Optional single positive point as [row, col]. Mutually exclusive with prompt."
                ),
                "min_score": _number("Minimum accepted mask score (default 0.2)."),
            },
        ),
        _tool(
            "back_project",
            (
                "Back-project one pixel or a rectangular pixel region through an existing episode RGB-D "
                "calibration. Use row/col for point mode or row_range/col_range for region mode."
            ),
            {
                "row": _nullable_integer("Pixel row (0=top) in the selected resolution image."),
                "col": _nullable_integer("Pixel column (0=left) in the selected resolution image."),
                "step": _nullable_integer("Depth/world-map step to use (default latest). 0 for initial."),
                "camera": {
                    "type": "string",
                                        "description": "Exact supplied RGB view name; omitted selects the first attached view.",
                },
                "row_range": _nullable_integer_array("Region mode: [r0, r1] pixel row window. Requires col_range."),
                "col_range": _nullable_integer_array("Region mode: [c0, c1] pixel col window. Requires row_range."),
                "z_min": _nullable_number("Region mode: keep only pixels with world z >= z_min."),
                "z_max": _nullable_number("Region mode: keep only pixels with world z <= z_max."),
            },
        ),
        ],
        supported,
    )


def _filter_supported_tools(tools: list[dict[str, Any]], supported: tuple[str, ...]) -> list[dict[str, Any]]:
    supported_set = {str(name) for name in supported}
    return [
        tool
        for tool in tools
        if str(tool.get("name") or "") not in ANALYTIC_PRIMITIVES
        or str(tool.get("name") or "") in supported_set
    ]


def _tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    *,
    required: tuple[str, ...] = (),
) -> dict[str, Any]:
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        parameters["required"] = list(required)
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": parameters,
        "strict": False,
    }


def _with_description(schema: dict[str, Any], description: str = "") -> dict[str, Any]:
    if description:
        schema["description"] = description
    return schema


def _string(description: str = "") -> dict[str, Any]:
    return _with_description({"type": "string"}, description)


def _number(description: str = "") -> dict[str, Any]:
    return _with_description({"type": "number"}, description)


def _integer(description: str = "") -> dict[str, Any]:
    return _with_description({"type": "integer"}, description)


def _nullable_number(description: str = "") -> dict[str, Any]:
    return _with_description({"type": ["number", "null"]}, description)


def _nullable_integer(description: str = "") -> dict[str, Any]:
    return _with_description({"type": ["integer", "null"]}, description)


def _xyz(description: str = "") -> dict[str, Any]:
    return _with_description(
        {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        description,
    )


def _xy(description: str = "") -> dict[str, Any]:
    return _with_description(
        {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        description,
    )


def _nullable_integer_pair(description: str = "") -> dict[str, Any]:
    return _with_description(
        {
            "type": ["array", "null"],
            "items": {"type": "integer"},
            "minItems": 2,
            "maxItems": 2,
        },
        description,
    )


def _nullable_integer_array(description: str = "") -> dict[str, Any]:
    return _with_description(
        {"type": ["array", "null"], "items": {"type": "integer"}},
        description,
    )


__all__ = [
    "VLA_DOUBLED_DEFAULT_CHUNKS",
    "VLA_PICK_DEFAULT_CHUNKS",
    "initial_user_prompt",
    "observation_prompt",
    "system_prompt",
    "tools_for",
]
