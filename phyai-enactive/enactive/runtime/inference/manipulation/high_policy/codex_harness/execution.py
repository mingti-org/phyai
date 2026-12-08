"""Grounding, gripper retention, and VLA macro execution state."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import numpy as np

from ..contract import (
    ANALYTIC_PRIMITIVES,
    ManipulationHighPolicyInput,
    ManipulationHighPolicyOutput,
)
from ._constants import (
    AIR_GRASP_MAX_OPENING_M,
    ANALYTIC_LIFT_MAX_XY_DRIFT_M,
    ANALYTIC_LIFT_MIN_M,
    COARSE_APPROACH_MAX_HEIGHT_M,
    COARSE_APPROACH_MIN_HEIGHT_M,
    FINE_CORRECTION_MAX_HEIGHT_M,
    FINE_CORRECTION_MIN_HEIGHT_M,
    FINE_CORRECTION_XY_TOL_M,
    GROUNDING_XY_TOL_M,
    HELD_OBJECT_COLOR_VERIFIED_MAX_EEF_DISTANCE_M,
    HELD_OBJECT_MAX_ABOVE_EEF_M,
    HELD_OBJECT_MAX_EEF_DISTANCE_M,
    HELD_OFFSET_INVALIDATION_ANGLE_RAD,
    HELD_ROUND_VESSEL_MAX_ABOVE_EEF_M,
    LIKELY_HELD_MAX_OPENING_M,
    LIKELY_HELD_MIN_OPENING_M,
    MEMORY_STOPWORDS,
    RELEASE_TARGET_MAX_ABOVE_M,
    RELEASE_TARGET_XY_TOL_M,
    SINGLE_CHUNK_PREGRASP_MAX_DISTANCE_M,
    SINGLE_CHUNK_PREGRASP_STANDOFF_M,
    VLA_RELEASED_MIN_OPENING_M,
)
from .prompt import TERMINAL_ACTIONS, VLA_DOUBLED_DEFAULT_CHUNKS, VLA_PICK_DEFAULT_CHUNKS
from .program import ProgramDecision, run_program


class InvalidVlaCommand(ValueError):
    """A planner tool call that should be corrected within the same turn."""


class CodexHarnessExecutionMixin:
    """Track one semantic primitive or repeated VLA macro to completion."""

    def transform_vla_actions(self, actions: np.ndarray) -> np.ndarray:
        macro = self._active_vla
        if macro is None or not macro.get("preserve_grip"):
            return actions
        guarded = np.asarray(actions, dtype=np.float32).copy()
        if guarded.ndim != 2 or guarded.shape[1] != 7:
            raise ValueError(f"grip-preserving VLA actions must have shape [N, 7], got {guarded.shape}")
        guarded[:, 6] = 1.0
        return guarded

    def _terminal_output(
        self,
        call: dict[str, Any],
        planner_input: ManipulationHighPolicyInput,
        *,
        round_index: int,
        semantic_step: int,
        cancel_event=None,
    ) -> ManipulationHighPolicyOutput:
        name = str(call["name"])
        arguments = dict(call.get("arguments") or {})
        if name == "execute_program":
            call = self._program_decision(arguments.get("code"), planner_input, cancel_event, semantic_step=semantic_step)
            name, arguments = call["name"], call["arguments"]
        terminal_debug: dict[str, Any] = {}
        self._select_tool_arm(name, arguments, planner_input)
        self._enforce_gripper_hold(name, arguments)
        self._enforce_release_at_destination(name, planner_input)
        self._enforce_pick_retention_check(name, arguments)
        if name in {"vla_pick", "vla_doubled"}:
            if not self._supports_grasp_macros(planner_input):
                raise InvalidVlaCommand("Client does not support grasp macros; select single_chunk")
            skill = "pick" if name == "vla_pick" else "doubled"
            arguments = self._start_vla_macro(skill, arguments, planner_input)
            name = "vla_act"
        elif name == "vla_act":
            if self.config.vla_tool_contract != "single_chunk":
                raise InvalidVlaCommand("direct vla_act is only available for single_chunk")
            prompt = self._validate_vla_prompt("act", arguments.get("prompt"))
            if (self._prompt_is_grasp_oriented(prompt) and planner_input.depth_views
                    and len(planner_input.metadata.get("eef_poses", {})) == 1):
                readiness = self._enforce_single_chunk_pregrasp_readiness(prompt, planner_input)
                terminal_debug["pregrasp_readiness"] = readiness
            arguments = {"prompt": prompt}
        if name in ANALYTIC_PRIMITIVES and name not in planner_input.supported_primitives:
            raise ValueError(f"client does not support manipulation primitive {name!r}")
        if name in {"move_to", "move_pose"}:
            self._bind_grounding_to_motion(arguments)
        summary = ""
        confidence = 0.0
        finish_status = ""
        if name == "finish":
            finish_status = str(arguments.get("status") or "").strip().lower()
            if finish_status not in {"success", "failure", "stuck"}:
                raise ValueError("finish status must be success, failure, or stuck")
            summary = str(arguments.pop("summary", "") or "")
            if (
                finish_status == "success"
                and not planner_input.task_success
                and planner_input.completion_authority != "high_policy_visual"
                and self.config.completion_mode != "planner_visual_environment_scored"
            ):
                raise ValueError("finish(status='success') rejected because environment task_success is false")
            confidence = 1.0 if finish_status == "success" else 0.0
        return ManipulationHighPolicyOutput(
            enabled=True,
            action=name,
            arguments=arguments,
            confidence=max(0.0, min(1.0, confidence)),
            summary=summary,
            debug={
                "provider": self.name,
                "tool_round": round_index + 1,
                **terminal_debug,
                **({"finish_status": finish_status} if finish_status else {}),
            },
        )

    def _program_decision(self, code, planner_input, cancel_event, *, semantic_step: int):
        def call_tool(name, arguments):
            if name in {"execute_program", "segment", "view_driver_state"}:
                raise ValueError(f"Program requested unavailable tool: {name}")
            self._validate_tool_call(name, arguments)
            if name in TERMINAL_ACTIONS:
                raise ProgramDecision(name, arguments)
            result = self._execute_local_tool(name, arguments, planner_input)
            result = self._json_safe(result)
            self._trace.append({"program_tool": name, "arguments": arguments, "result": result})
            self._record_event("tool_call", name, status="error" if result.get("error") else "ok",
                               arguments=arguments, result=result, semantic_step=semantic_step)
            return result

        observation = self._json_safe({
            "step_id": planner_input.step_id,
            "proprio_state": planner_input.proprio_state,
            "eef_poses": planner_input.metadata.get("eef_poses", {}),
            "last_primitive_result": planner_input.last_primitive_result,
        })
        try:
            run_program(code, observation=observation, call_tool=call_tool,
                        check_cancelled=lambda: self._raise_if_cancelled(cancel_event))
        except ProgramDecision as decision:
            return decision.call
        except (ArithmeticError, LookupError, TypeError, SyntaxError, RecursionError) as exc:
            raise ValueError(f"Program failed: {exc}") from exc

    def _start_vla_macro(
        self,
        skill: str,
        arguments: dict[str, Any],
        planner_input: ManipulationHighPolicyInput,
    ) -> dict[str, Any]:
        prompt = self._validate_vla_prompt(skill, arguments.get("prompt"))
        if (
            skill == "pick"
            and self.config.vla_pick_contract == "grasp_only"
            and self._prompt_requests_post_grasp_action(prompt)
        ):
            raise InvalidVlaCommand(
                "grasp_only vla_pick rejected: requires a target-local grasp prompt; keep "
                "transport, placement, release, exclusions, and recovery state in High Policy"
            )
        retry_source_xyz = None
        if skill == "pick" and self._pick_recovery is not None:
            raw_retry_source = self._pick_recovery.get("source_xyz")
            if isinstance(raw_retry_source, list) and len(raw_retry_source) == 3:
                retry_source_xyz = list(raw_retry_source)
        if skill == "pick":
            self._select_grasp_grounding_for_vla(prompt)
        source_xyz = self._grasp_source_xyz() or retry_source_xyz
        if skill == "pick":
            self._pick_retention_check = None
            self._held_object_grounding = None
            self._held_object_intent = None
            self._placement_groundings.clear()
        if skill == "pick" and self._pick_recovery is not None:
            self._trace.append({"pick_recovery_context": self._json_safe(self._pick_recovery)})
            self._pick_recovery = None
        default_chunks = VLA_PICK_DEFAULT_CHUNKS if skill == "pick" else VLA_DOUBLED_DEFAULT_CHUNKS
        max_chunks_raw = arguments.get("max_chunks")
        lift_thresh_raw = arguments.get("lift_thresh")
        closed_thresh_raw = arguments.get("gripper_closed_thresh")
        max_chunks = int(default_chunks if max_chunks_raw is None else max_chunks_raw)
        if max_chunks < 1:
            raise InvalidVlaCommand("max_chunks must be a positive integer")
        active_vla = {
            "skill": skill,
            "prompt": prompt,
            "max_chunks": max_chunks,
            "chunks_used": 0,
            "last_sequence": None,
            "started_holding": bool(self._gripper_hold_active),
            "preserve_grip": False,
        }
        if skill == "doubled":
            eef = self._eef_position(planner_input)
            _, gripper_opening = self._eef_z_gripper(planner_input)
            active_vla.update(
                {
                    "final_eef_pos": eef.round(6).tolist(),
                    "final_gripper_opening": gripper_opening,
                }
            )
        tool_arguments = {
            "prompt": prompt,
            "skill": skill,
            "max_chunks": max_chunks,
        }
        if skill == "pick":
            lift_thresh = float(0.05 if lift_thresh_raw is None else lift_thresh_raw)
            closed_thresh = float(0.06 if closed_thresh_raw is None else closed_thresh_raw)
            if not np.isfinite(lift_thresh) or lift_thresh < 0.0:
                raise InvalidVlaCommand("lift_thresh must be a finite non-negative number")
            if not np.isfinite(closed_thresh) or closed_thresh < 0.0:
                raise InvalidVlaCommand("gripper_closed_thresh must be a finite non-negative number")
            if self.config.vla_pick_contract == "grasp_only" and (
                lift_thresh > 0.20 or closed_thresh <= 0.0
            ):
                raise InvalidVlaCommand(
                    "grasp_only vla_pick rejected disabled grasp early-exit thresholds: "
                    "use lift_thresh <= 0.20 and gripper_closed_thresh > 0, then perform "
                    "transport, placement, and release with analytic primitives"
                )
            eef_z, gripper_opening = self._eef_z_gripper(planner_input)
            active_vla.update(
                {
                    "lift_thresh": lift_thresh,
                    "gripper_closed_thresh": closed_thresh,
                    "start_eef_z": eef_z,
                    "min_eef_z": eef_z,
                    "post_min_peak_eef_z": eef_z,
                    "min_gripper_opening": gripper_opening,
                    "final_gripper_opening": gripper_opening,
                    "source_xyz": source_xyz,
                }
            )
            tool_arguments.update(
                {
                    "lift_thresh": lift_thresh,
                    "gripper_closed_thresh": closed_thresh,
                }
            )
        self._active_vla = active_vla
        return tool_arguments

    @staticmethod
    def _empty_grasp_grounding() -> dict[str, Any]:
        return {
            "coarse_grounded": False,
            "coarse_approached": False,
            "fine_grounded": False,
            "fine_corrected": False,
        }

    @staticmethod
    def _prompt_is_grasp_oriented(prompt: str) -> bool:
        text = str(prompt or "").casefold()
        if re.search(r"\b(?:grasp|grab|pick\s*up|close\s+(?:on|around)|lift)\b", text):
            return True
        return any(phrase in text for phrase in ("抓", "夹住", "拿起", "拾取", "提起"))

    @staticmethod
    def _recommended_pregrasp_xyz(
        eef_xyz: np.ndarray,
        grounding_xyz: np.ndarray,
    ) -> np.ndarray:
        approach = np.asarray(eef_xyz, dtype=np.float64) - np.asarray(grounding_xyz, dtype=np.float64)
        norm = float(np.linalg.norm(approach))
        if norm <= 1e-9:
            approach = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            approach /= norm
        return np.asarray(grounding_xyz, dtype=np.float64) + SINGLE_CHUNK_PREGRASP_STANDOFF_M * approach

    def _single_chunk_pregrasp_readiness(
        self,
        planner_input: ManipulationHighPolicyInput,
    ) -> dict[str, Any]:
        current_step = self._step_for_input(planner_input)
        grounding = self._grasp_grounding
        fine_xyz = grounding.get("fine_xyz")
        accepted = bool(grounding.get("fine_accepted", False))
        camera = str(grounding.get("fine_camera") or "")
        grounding_step = int(grounding.get("fine_step", -1))
        eef = self._eef_position(planner_input)
        eef_valid = eef is not None
        point = np.asarray(fine_xyz, dtype=np.float64) if isinstance(fine_xyz, list) else np.asarray([])
        point_valid = point.shape == (3,) and np.isfinite(point).all()
        distance = float(np.linalg.norm(eef - point)) if eef_valid and point_valid else None
        recommended = (
            self._recommended_pregrasp_xyz(eef, point).round(6).tolist()
            if eef_valid and point_valid
            else None
        )
        fine_staging = grounding.get("fine_correction")
        fine_staging = fine_staging if isinstance(fine_staging, dict) else {}
        chosen_pregrasp = fine_staging.get("target_xyz", fine_staging.get("target"))
        if not isinstance(chosen_pregrasp, list) or len(chosen_pregrasp) != 3:
            chosen_pregrasp = None
        fresh = grounding_step == current_step
        ready = bool(
            accepted
            and camera == "wrist"
            and fresh
            and distance is not None
            and distance <= SINGLE_CHUNK_PREGRASP_MAX_DISTANCE_M
        )
        if not accepted or camera != "wrist" or not point_valid:
            reason = "fresh_accepted_wrist_grounding_required"
        elif not fresh:
            reason = "wrist_grounding_is_stale_after_motion"
        elif distance is None or distance > SINGLE_CHUNK_PREGRASP_MAX_DISTANCE_M:
            reason = "eef_is_outside_pregrasp_distance"
        else:
            reason = "ready"
        return {
            "ready": ready,
            "reason": reason,
            "current_step": current_step,
            "grounding_step": grounding_step,
            "grounding_accepted": accepted,
            "grounding_camera": camera,
            "grounding_score": grounding.get("fine_score"),
            "grounding_prompt": str(grounding.get("fine_prompt") or ""),
            "grounding_prompt_tokens": list(grounding.get("fine_prompt_tokens") or ()),
            "grounding_xyz": point.round(6).tolist() if point_valid else None,
            "eef_xyz": eef.round(6).tolist() if eef_valid else None,
            "distance_m": distance,
            "max_distance_m": SINGLE_CHUNK_PREGRASP_MAX_DISTANCE_M,
            "recommended_pregrasp_xyz": recommended,
            "recommended_standoff_m": SINGLE_CHUNK_PREGRASP_STANDOFF_M,
            "chosen_pregrasp_xyz": chosen_pregrasp,
            "fine_staging_converged": bool(
                fine_staging.get("converged") and fine_staging.get("position_reached")
            ),
            "fine_staging_result": self._json_safe(fine_staging) if fine_staging else None,
        }

    def _enforce_single_chunk_pregrasp_readiness(
        self,
        prompt: str,
        planner_input: ManipulationHighPolicyInput,
    ) -> dict[str, Any]:
        self._select_grasp_grounding_for_vla(
            prompt,
            current_step=self._step_for_input(planner_input),
        )
        readiness = self._single_chunk_pregrasp_readiness(planner_input)
        if not readiness["ready"]:
            suggestion = readiness.get("recommended_pregrasp_xyz")
            raise InvalidVlaCommand(
                "grasp-oriented vla_act pregrasp gate rejected: "
                f"{readiness['reason']} (distance={readiness['distance_m']}, "
                f"limit={SINGLE_CHUNK_PREGRASP_MAX_DISTANCE_M:.3f} m, current_step={readiness['current_step']}, "
                f"grounding_step={readiness['grounding_step']}). Obtain an accepted wrist/high "
                "segmentation after the latest motion, move_to or move_pose near its graspable part"
                + (f" (recommended pregrasp xyz={suggestion})" if suggestion is not None else "")
                + ", then re-segment from wrist before calling vla_act."
            )
        return readiness

    def _grasp_source_xyz(self) -> list[float] | None:
        """Return the semantic agentview anchor used to verify source clearance."""
        for key in ("coarse_xyz", "fine_xyz"):
            raw = self._grasp_grounding.get(key)
            if not isinstance(raw, list):
                continue
            point = np.asarray(raw, dtype=np.float64)
            if point.shape == (3,) and np.isfinite(point).all():
                return point.round(6).tolist()
        return None

    @staticmethod
    def _grounding_prompt_tokens(prompt: str, *, pick_source: bool = False) -> set[str]:
        text = prompt.casefold()
        if pick_source:
            text = re.sub(r"^\s*(?:pick\s+up|grasp|take|put|place|move)\s+", "", text)
            text = re.split(
                r"\b(?:(?:and\s+)?then\s+)?(?:place|put|insert|carry|move|transport|deliver)\b"
                r"|\b(?:on|in|inside|into|to)\b",
                text,
                maxsplit=1,
            )[0]
        tokens = set(re.findall(r"[a-z0-9]+", text)) - MEMORY_STOPWORDS
        normalized: set[str] = set()
        aliases = {
            "mug": "cup",
            "mugs": "cup",
            "cups": "cup",
        }
        for token in tokens:
            token = aliases.get(token, token)
            if len(token) > 4 and token.endswith("s"):
                token = token[:-1]
            normalized.add(token)
        return normalized

    @staticmethod
    def _is_current_single_chunk_fine_grounding(
        grounding: dict[str, Any],
        *,
        current_step: int,
    ) -> bool:
        if (
            not grounding.get("fine_grounded")
            or grounding.get("fine_accepted") is not True
            or str(grounding.get("fine_camera") or "") != "wrist"
        ):
            return False
        fine_xyz = grounding.get("fine_xyz")
        if not isinstance(fine_xyz, list):
            return False
        point = np.asarray(fine_xyz, dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            return False
        try:
            return int(grounding.get("fine_step", -1)) == current_step
        except (TypeError, ValueError):
            return False

    def _select_grasp_grounding_for_vla(
        self,
        prompt: str,
        *,
        current_step: int | None = None,
    ) -> None:
        prompt_tokens = self._grounding_prompt_tokens(prompt, pick_source=True)
        matches: list[tuple[int, int, dict[str, Any]]] = []
        for sequence, grounding in enumerate(self._coarse_groundings.values()):
            grounding_tokens = set(grounding.get("prompt_tokens") or ())
            overlap = len(prompt_tokens & grounding_tokens)
            if not overlap:
                continue
            if current_step is not None and not self._is_current_single_chunk_fine_grounding(
                grounding,
                current_step=current_step,
            ):
                continue
            matches.append((overlap, sequence, grounding))
        if matches:
            if current_step is None:
                selected = max(matches, key=lambda item: (item[0], -item[1]))
            else:
                selected = max(
                    matches,
                    key=lambda item: (item[0], int(item[2]["fine_step"]), item[1]),
                )
            self._grasp_grounding = selected[2]

    def _bind_grounding_to_motion(self, arguments: dict[str, Any]) -> None:
        xyz = arguments.get("xyz")
        if not isinstance(xyz, list) or len(xyz) != 3:
            return
        target = np.asarray(xyz, dtype=np.float64)
        if target.shape != (3,) or not np.isfinite(target).all():
            return

        active = self._grasp_grounding
        fine = active.get("fine_xyz")
        if active.get("fine_grounded") and not active.get("fine_corrected") and isinstance(fine, list):
            fine_point = np.asarray(fine, dtype=np.float64)
            distance = float(np.linalg.norm(target - fine_point))
            xy_error = float(np.linalg.norm(target[:2] - fine_point[:2]))
            height = float(target[2] - fine_point[2])
            single_chunk_target = (
                self.config.vla_tool_contract == "single_chunk"
                and distance <= SINGLE_CHUNK_PREGRASP_MAX_DISTANCE_M
            )
            macro_target = (
                xy_error <= FINE_CORRECTION_XY_TOL_M
                and FINE_CORRECTION_MIN_HEIGHT_M <= height <= FINE_CORRECTION_MAX_HEIGHT_M
            )
            if single_chunk_target or macro_target:
                arguments["grounding_id"] = str(active["grounding_id"])
                arguments["grounding_stage"] = "fine_correction"
                arguments["grounding_distance_m"] = distance
                return

        matches: list[tuple[float, dict[str, Any]]] = []
        for grounding in self._coarse_groundings.values():
            coarse = grounding.get("coarse_xyz")
            if grounding.get("coarse_approached") or not isinstance(coarse, list):
                continue
            coarse_point = np.asarray(coarse, dtype=np.float64)
            xy_error = float(np.linalg.norm(target[:2] - coarse_point[:2]))
            height = float(target[2] - coarse_point[2])
            if (
                xy_error <= GROUNDING_XY_TOL_M
                and COARSE_APPROACH_MIN_HEIGHT_M <= height <= COARSE_APPROACH_MAX_HEIGHT_M
            ):
                score = xy_error + abs(height - 0.5 * (COARSE_APPROACH_MIN_HEIGHT_M + COARSE_APPROACH_MAX_HEIGHT_M))
                matches.append((score, grounding))
        if not matches:
            return
        _, grounding = min(matches, key=lambda item: item[0])
        self._grasp_grounding = grounding
        arguments["grounding_id"] = str(grounding["grounding_id"])
        arguments["grounding_stage"] = "coarse_approach"

    def _record_grounding(
        self,
        result: dict[str, Any],
        planner_input: ManipulationHighPolicyInput | None = None,
        *,
        prompt: str = "",
    ) -> None:
        if not isinstance(result, dict) or result.get("error"):
            return
        camera = str(result.get("camera") or "")
        resolution = str(result.get("resolution") or "low")
        xyz = result.get("world_xyz", result.get("center_xyz", result.get("xyz")))
        if not isinstance(xyz, list) or len(xyz) != 3:
            return
        point = np.asarray(xyz, dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            return
        self._record_placement_grounding(result, point=point, prompt=prompt)
        if camera == "agentview" and resolution == "high":
            self._grounding_sequence += 1
            grounding_id = f"{self._episode_id or 'episode'}:{self._grounding_sequence}"
            grounding = self._empty_grasp_grounding()
            grounding.update(
                {
                    "grounding_id": grounding_id,
                    "coarse_grounded": True,
                    "coarse_xyz": point.round(6).tolist(),
                    "prompt": prompt,
                    "prompt_tokens": sorted(self._grounding_prompt_tokens(prompt)),
                }
            )
            self._coarse_groundings[grounding_id] = grounding
            if not self._grasp_grounding.get("coarse_grounded"):
                self._grasp_grounding = grounding
            result["grounding_id"] = grounding_id
            self._trace.append({"coarse_grounding": self._json_safe(result)})
            return
        if camera != "wrist" or resolution != "high":
            return
        single_chunk_contract = self.config.vla_tool_contract == "single_chunk"
        if single_chunk_contract and (result.get("accepted") is not True or "score" not in result):
            return
        coarse = self._grasp_grounding.get("coarse_xyz")
        if not self._grasp_grounding.get("coarse_approached") or not isinstance(coarse, list):
            result["grounding_error"] = "wrist refinement requires a completed coarse approach"
            return
        alignment_error = float(np.linalg.norm(point[:2] - np.asarray(coarse)[:2]))
        result["coarse_alignment_error_m"] = round(alignment_error, 6)
        if not single_chunk_contract and alignment_error > GROUNDING_XY_TOL_M:
            result["grounding_error"] = "wrist target is more than 5 cm from the agentview anchor; re-check identity"
            return
        result_step = result.get("step")
        if result_step is None:
            result_step = self._step_for_input(planner_input) if planner_input is not None else 0
        self._grasp_grounding.update(
            {
                "fine_grounded": True,
                "fine_corrected": False,
                "fine_xyz": point.round(6).tolist(),
                "fine_accepted": result.get("accepted") is True if single_chunk_contract else True,
                "fine_camera": camera,
                "fine_score": result.get("score"),
                "fine_step": int(result_step),
                "fine_prompt": prompt,
                "fine_prompt_tokens": sorted(self._grounding_prompt_tokens(prompt)),
            }
        )
        if planner_input is not None:
            self._mark_fine_corrected_from_current_pose(planner_input)
        self._trace.append({"fine_grounding": self._json_safe(result)})

    def _record_placement_grounding(
        self,
        result: dict[str, Any],
        *,
        point: np.ndarray,
        prompt: str,
    ) -> None:
        """Retain post-grasp destination evidence separately from grasp grounding."""
        if (
            not self._gripper_hold_active
            or result.get("camera") != "agentview"
            or result.get("resolution") != "high"
            or ("score" in result and result.get("accepted") is not True)
        ):
            return
        step = int(result.get("step", 0))
        prompt_tokens = self._grounding_prompt_tokens(prompt)
        if prompt_tokens & self._task_object_tokens():
            return
        if not prompt_tokens and self._fallback_intent_owner(step) == "held_object":
            return
        grounding = {
            "step": step,
            "world_xyz": point.round(6).tolist(),
            "prompt": prompt,
            "source": "segment" if "score" in result else "back_project",
        }
        for key in ("world_min_xyz", "world_max_xyz"):
            raw = result.get(key)
            if isinstance(raw, list) and len(raw) == 3:
                values = np.asarray(raw, dtype=np.float64)
                if np.isfinite(values).all():
                    grounding[key] = values.round(6).tolist()
        self._placement_groundings.append(grounding)
        self._placement_groundings = self._placement_groundings[-12:]
        result["placement_grounding"] = self._json_safe(grounding)
        result["transport_readiness"] = {
            "ready": True,
            "reason": "fresh_accepted_destination_grounding",
            "destination_step": step,
            "destination_prompt": prompt,
        }

    def _mark_fine_corrected_from_current_pose(
        self,
        planner_input: ManipulationHighPolicyInput,
    ) -> None:
        fine = self._grasp_grounding.get("fine_xyz")
        if not isinstance(fine, list):
            return
        eef = self._eef_position(planner_input)
        if eef is None:
            return
        fine_point = np.asarray(fine, dtype=np.float64)
        distance = float(np.linalg.norm(eef - fine_point))
        xy_error = float(np.linalg.norm(eef[:2] - fine_point[:2]))
        height = float(eef[2] - fine_point[2])
        single_chunk_ready = (
            self.config.vla_tool_contract == "single_chunk"
            and distance <= SINGLE_CHUNK_PREGRASP_MAX_DISTANCE_M
        )
        macro_ready = (
            xy_error <= FINE_CORRECTION_XY_TOL_M
            and FINE_CORRECTION_MIN_HEIGHT_M <= height <= FINE_CORRECTION_MAX_HEIGHT_M
        )
        if single_chunk_ready or macro_ready:
            self._grasp_grounding["fine_corrected"] = True
            self._grasp_grounding["fine_correction"] = {
                "source": "current_pose_already_within_tolerance",
                "final_eef_pos": eef.round(6).tolist(),
                "distance_m": round(distance, 6),
                "xy_error_m": round(xy_error, 6),
                "height_m": round(height, 6),
            }

    def _continue_vla_macro(
        self,
        planner_input: ManipulationHighPolicyInput,
    ) -> ManipulationHighPolicyOutput | None:
        macro = self._active_vla
        if macro is None:
            return None
        result = planner_input.last_primitive_result
        if not isinstance(result, dict) or result.get("action") != "vla_act":
            self._finish_vla_macro(success=False, reason="missing_vla_chunk_result")
            return None
        sequence = result.get("sequence", planner_input.step_id)
        if sequence != macro["last_sequence"]:
            macro["last_sequence"] = sequence
            macro["chunks_used"] += 1
            if macro["skill"] == "pick":
                self._update_vla_diagnostics(macro, planner_input, result)
            else:
                self._update_vla_contact_diagnostics(macro, planner_input, result)
            event_sequence = macro.get("_event_sequence")
            if isinstance(event_sequence, int):
                self._update_event(
                    event_sequence,
                    status="running",
                    progress={
                        "current": int(macro["chunks_used"]),
                        "total": int(macro["max_chunks"]),
                        "unit": "chunk",
                    },
                )

        if planner_input.task_success:
            self._finish_vla_macro(success=True, reason="environment_success")
            return None

        if (
            macro["skill"] == "doubled"
            and macro.get("started_holding")
            and float(macro.get("final_gripper_opening", 0.0)) >= VLA_RELEASED_MIN_OPENING_M
        ):
            self._finish_vla_macro(success=False, reason="object_release_detected")
            return None

        if macro["skill"] == "pick":
            descent = float(macro["start_eef_z"] - macro["min_eef_z"])
            ascent = float(macro["post_min_peak_eef_z"] - macro["min_eef_z"])
            closed = float(macro["final_gripper_opening"]) < float(macro["gripper_closed_thresh"])
            if descent >= 0.10 and ascent >= float(macro["lift_thresh"]) and closed:
                self._finish_vla_macro(success=True, reason="pick_heuristic")
                return None

        if int(macro["chunks_used"]) >= int(macro["max_chunks"]):
            self._finish_vla_macro(success=False, reason="max_chunks")
            return None

        continuation_arguments = {key: macro[key] for key in ("prompt", "skill", "max_chunks")}
        if macro["skill"] == "pick":
            continuation_arguments.update(
                {
                    "lift_thresh": macro["lift_thresh"],
                    "gripper_closed_thresh": macro["gripper_closed_thresh"],
                }
            )
        return ManipulationHighPolicyOutput(
            enabled=True,
            action="vla_act",
            arguments=continuation_arguments,
            debug={
                "provider": self.name,
                "continuation": True,
                "chunk_index": int(macro["chunks_used"]) + 1,
                "semantic_step": macro.get("_semantic_step"),
            },
        )

    def _update_vla_diagnostics(
        self,
        macro: dict[str, Any],
        planner_input: ManipulationHighPolicyInput,
        result: dict[str, Any],
    ) -> None:
        z_trace = result.get("eef_z_trace")
        if not isinstance(z_trace, list) or not z_trace:
            z, _ = self._eef_z_gripper(planner_input)
            z_trace = [z]
        for raw_z in z_trace:
            z = float(raw_z)
            if z < float(macro["min_eef_z"]):
                macro["min_eef_z"] = z
                macro["post_min_peak_eef_z"] = z
            else:
                macro["post_min_peak_eef_z"] = max(
                    float(macro["post_min_peak_eef_z"]),
                    z,
                )

        gripper_trace = result.get("gripper_opening_trace")
        if not isinstance(gripper_trace, list) or not gripper_trace:
            _, opening = self._eef_z_gripper(planner_input)
            gripper_trace = [opening]
        openings = [float(value) for value in gripper_trace]
        macro["min_gripper_opening"] = min(
            float(macro["min_gripper_opening"]),
            *openings,
        )
        macro["final_gripper_opening"] = openings[-1]

    def _update_vla_contact_diagnostics(
        self,
        macro: dict[str, Any],
        planner_input: ManipulationHighPolicyInput,
        result: dict[str, Any],
    ) -> None:
        final_eef_pos = result.get("final_eef_pos")
        if not isinstance(final_eef_pos, list) or len(final_eef_pos) != 3:
            eef = self._eef_position(planner_input)
            final_eef_pos = eef.tolist()
        final = np.asarray(final_eef_pos, dtype=np.float64)
        if final.shape == (3,) and np.isfinite(final).all():
            macro["final_eef_pos"] = final.round(6).tolist()
        gripper_trace = result.get("gripper_opening_trace")
        if not isinstance(gripper_trace, list) or not gripper_trace:
            _, opening = self._eef_z_gripper(planner_input)
            gripper_trace = [opening]
        openings = [float(value) for value in gripper_trace if np.isfinite(float(value))]
        if openings:
            macro["final_gripper_opening"] = openings[-1]

    def _finish_vla_macro(self, *, success: bool, reason: str) -> None:
        macro = self._active_vla
        if macro is None:
            return
        summary = {
            key: self._json_safe(value)
            for key, value in macro.items()
            if key != "last_sequence" and not key.startswith("_")
        }
        summary.update({"success": bool(success), "reason": reason})
        if macro["skill"] == "pick":
            final_opening = float(summary["final_gripper_opening"])
            if final_opening <= AIR_GRASP_MAX_OPENING_M:
                retention_assessment = "air_likely"
            elif LIKELY_HELD_MIN_OPENING_M <= final_opening <= LIKELY_HELD_MAX_OPENING_M:
                retention_assessment = "object_possible"
            else:
                retention_assessment = "uncertain"
            possible_retention = bool(success) or final_opening <= float(summary["gripper_closed_thresh"])
            summary.update(
                {
                    "descent_m": float(summary["start_eef_z"] - summary["min_eef_z"]),
                    "post_min_ascent_m": float(summary["post_min_peak_eef_z"] - summary["min_eef_z"]),
                    "retention_assessment": retention_assessment,
                    "retention_verified": False,
                    "transport_allowed": False,
                    "retention_check_required": possible_retention,
                }
            )
            if possible_retention:
                self._pick_retention_check = {
                    "source": "vla_pick",
                    "assessment": retention_assessment,
                    "final_gripper_opening": final_opening,
                    "observation_seen": False,
                    "source_check_completed": False,
                    "source_xyz": summary.get("source_xyz") or self._grasp_source_xyz(),
                }
        vla_release_detected = bool(
            macro["skill"] == "doubled"
            and macro.get("started_holding")
            and float(summary.get("final_gripper_opening", 0.0)) >= VLA_RELEASED_MIN_OPENING_M
        )
        if vla_release_detected:
            summary["object_release_detected"] = True
            self._gripper_hold_active = False
            self._pick_retention_check = None
            self._held_object_grounding = None
            self._held_object_intent = None
        self._completed_vla_result = dict(summary)
        self._trace.append({"vla_macro_result": summary})
        event_sequence = macro.get("_event_sequence")
        semantic_step = macro.get("_semantic_step")
        if isinstance(event_sequence, int):
            self._update_event(
                event_sequence,
                status="ok" if success else "error",
                result=summary,
                progress={
                    "current": int(summary["chunks_used"]),
                    "total": int(summary["max_chunks"]),
                    "unit": "chunk",
                },
            )
        self._record_event(
            "macro_result",
            "vla_act",
            status="ok" if success else "error",
            result=summary,
            semantic_step=semantic_step if isinstance(semantic_step, int) else None,
        )
        if macro["skill"] == "pick" and not success:
            self._pick_recovery = {
                "failed_prompt": str(macro["prompt"]),
                "failure_reason": str(reason),
                "source_xyz": summary.get("source_xyz"),
                "grounded": False,
                "fine_grounded": False,
                "repositioned": False,
            }
            self._trace.append({"pick_recovery_required": self._json_safe(self._pick_recovery)})
            self._record_pick_failure_memory(summary)
        if macro["skill"] == "pick":
            self._coarse_groundings.clear()
            self._grasp_grounding = self._empty_grasp_grounding()
        self._active_vla = None
        self._active_action_event_sequence = None
        self._active_action_semantic_step = None
        self._active_action_name = ""

    def _record_pick_retention_observation(self, result: dict[str, Any]) -> None:
        check = self._pick_retention_check
        if check is None or result.get("error"):
            return
        if check.get("source") == "analytic_grasp" and not check.get("lift_completed"):
            result["pick_retention_check"] = {
                **self._json_safe(check),
                "transport_allowed": False,
                "instruction": "Lift straight up with gripper=+1 before inspecting retention.",
            }
            return
        snapshot = self._observation_history.get(int(result.get("step", -1)))
        opening = self._gripper_opening(snapshot) if snapshot is not None else None
        if opening is not None:
            check["final_gripper_opening"] = opening
            if opening <= AIR_GRASP_MAX_OPENING_M:
                check["assessment"] = "air_likely"
        check["source_check_required"] = True
        check["source_check_completed"] = False
        check["source_object_present"] = False
        check["retention_observation_step"] = int(result.get("step", 0))
        check["observation_seen"] = True
        result["pick_retention_check"] = {
            **self._json_safe(check),
            "transport_allowed": False,
            "instruction": (
                "The gripper closed almost completely, so the pick heuristic is an air-grasp warning. "
                "Before transport, text-segment the task target in current agentview to verify that it "
                "moved above the recorded source; release immediately if it remains at source height."
                if check["assessment"] == "air_likely"
                else "Inspect both attached views, then text-segment the task target in current agentview. "
                "Transport only if it is visibly retained and elevated above the recorded source."
            ),
        }

    def _record_pick_source_observation(
        self,
        arguments: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        check = self._pick_retention_check
        prompt_tokens = self._grounding_prompt_tokens(str(arguments.get("prompt") or ""))
        target_tokens = self._task_object_tokens()
        xyz = result.get("world_xyz")
        if (
            check is None
            or not check.get("source_check_required")
            or not result.get("found")
            or result.get("error")
            or result.get("camera") != "agentview"
            or result.get("resolution") != "high"
            or not (prompt_tokens & target_tokens)
            or not isinstance(xyz, list)
            or len(xyz) != 3
            or int(result.get("step", 0)) < int(check.get("retention_observation_step", 0))
        ):
            return
        observed = np.asarray(xyz, dtype=np.float64)
        source_raw = check.get("source_xyz") or check.get("grasp_eef_pos")
        source = np.asarray(source_raw, dtype=np.float64) if isinstance(source_raw, list) else np.asarray([])
        if (
            observed.shape != (3,)
            or source.shape != (3,)
            or not np.isfinite(observed).all()
            or not np.isfinite(source).all()
        ):
            return
        # A failed contact can shove the target sideways on its support. Only a
        # verified height increase is evidence that it left the source surface.
        at_source = float(observed[2] - source[2]) <= 0.025
        check["source_check_completed"] = True
        check["source_object_present"] = at_source
        check["source_check_required"] = at_source
        check["source_observation"] = {
            "step": int(result.get("step", 0)),
            "world_xyz": observed.round(6).tolist(),
            "source_xyz": source.round(6).tolist(),
        }
        if not at_source:
            check["assessment"] = "object_possible"
            self._set_held_object_grounding(result)
            if check.get("source") == "vla_pick":
                self._pick_recovery = None
        result["pick_source_check"] = {
            "source_object_present": at_source,
            "transport_allowed": not at_source,
            "instruction": (
                "Target remains at the grasp source; release the empty gripper immediately."
                if at_source
                else "Target is elevated above the source; transport may proceed while holding gripper=+1."
            ),
        }

    def _record_current_held_object_grounding(
        self,
        arguments: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        if not self._gripper_hold_active:
            return
        if result.get("camera") != "agentview" or result.get("resolution") != "high":
            return
        prompt = str(arguments.get("prompt") or "").casefold()
        prompt_tokens = self._grounding_prompt_tokens(prompt)
        task_object_tokens = self._task_object_tokens()
        is_held_prompt = any(token in prompt for token in ("gripper", "held", "holding", "in hand"))
        if is_held_prompt or bool(prompt_tokens & task_object_tokens):
            self._ensure_held_object_intent(
                int(result.get("step", 0)),
                str(arguments.get("prompt") or "").strip(),
            )
            if result.get("found") and not result.get("error") and self._set_held_object_grounding(result, source="text"):
                self._held_object_intent = None
            return
        if arguments.get("point") is not None and result.get("found"):
            self._record_held_object_fallback(result, source="point")

    def _ensure_held_object_intent(self, step: int, prompt: str) -> None:
        intent = self._held_object_intent
        if intent is not None and int(intent.get("step", -1)) == step:
            return
        self._perception_intent_sequence += 1
        self._held_object_intent = {
            "step": step,
            "prompt": prompt,
            "order": self._perception_intent_sequence,
        }

    def _task_object_tokens(self) -> set[str]:
        instruction_tokens = self._grounding_prompt_tokens(self._episode_instruction, pick_source=True)
        fixture_tokens = {
            "close",
            "closed",
            "door",
            "in",
            "inside",
            "interior",
            "it",
            "opening",
            "shut",
        }
        return instruction_tokens - MEMORY_STOPWORDS - fixture_tokens

    def _record_held_object_fallback(self, result: dict[str, Any], *, source: str) -> None:
        intent = self._held_object_intent
        result_step = int(result.get("step", 0))
        if (
            not self._gripper_hold_active
            or intent is None
            or result.get("camera") != "agentview"
            or result.get("resolution") != "high"
            or result_step != int(intent["step"])
            or result.get("error")
            or "grounding_error" in result
            or (source == "back_project" and result.get("mode") == "region")
            or self._fallback_intent_owner(result_step) != "held_object"
        ):
            return
        if self._set_held_object_grounding(result, source=source):
            self._held_object_intent = None

    def _set_held_object_grounding(self, result: dict[str, Any], *, source: str = "text") -> bool:
        xyz = result.get("world_xyz")
        if not isinstance(xyz, list) or len(xyz) != 3:
            return False
        object_xyz = np.asarray(xyz, dtype=np.float64)
        step = int(result.get("step", 0))
        snapshot = self._observation_history.get(step)
        if snapshot is None:
            return False
        eef = self._eef_position(snapshot)
        if eef is None or not np.isfinite(object_xyz).all():
            return False
        offset = object_xyz - eef
        distance = float(np.linalg.norm(offset))
        profile = result.get("color_profile")
        color_verified = isinstance(profile, dict) and not self._color_identity_warning(
            self._episode_instruction,
            profile,
        )
        distance_limit = (
            HELD_OBJECT_COLOR_VERIFIED_MAX_EEF_DISTANCE_M
            if color_verified
            else HELD_OBJECT_MAX_EEF_DISTANCE_M
        )
        if distance > distance_limit:
            result["held_object_grounding_error"] = (
                f"candidate is {distance:.3f} m from the end effector; held-object limit is "
                f"{distance_limit:.3f} m"
            )
            return False
        task_tokens = self._task_object_tokens()
        max_above_eef = (
            HELD_ROUND_VESSEL_MAX_ABOVE_EEF_M
            if task_tokens & {"bowl", "cup", "mug"}
            else HELD_OBJECT_MAX_ABOVE_EEF_M
        )
        if float(offset[2]) > max_above_eef:
            result["held_object_grounding_error"] = (
                f"candidate center is {offset[2]:.3f} m above the end effector; this is more likely "
                f"the robot wrist or gripper than the held task object (limit {max_above_eef:.3f} m)"
            )
            return False
        self._held_object_grounding = {
            "step": step,
            "world_xyz": object_xyz.round(6).tolist(),
            "eef_xyz": eef.round(6).tolist(),
            "object_from_eef_xyz": offset.round(6).tolist(),
            "source": source,
        }
        result["held_object_grounding"] = self._json_safe(self._held_object_grounding)
        return True

    def _record_transport_loss_observation(
        self,
        arguments: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        if (
            not self._gripper_hold_active
            or self._pick_retention_check is not None
            or not result.get("found")
            or result.get("error")
        ):
            return
        if result.get("camera") != "agentview" or result.get("resolution") != "high":
            return
        prompt = str(arguments.get("prompt") or "").casefold()
        prompt_tokens = set(re.findall(r"[a-z0-9]+", prompt))
        explicit_loss_prompt = any(
            token in prompt for token in ("dropped", "fallen", "lying", "on the table", "beside")
        )
        task_object_prompt = bool(prompt_tokens & self._task_object_tokens())
        if not explicit_loss_prompt and not task_object_prompt:
            return
        xyz = result.get("world_xyz")
        step = int(result.get("step", 0))
        snapshot = self._observation_history.get(step)
        if not isinstance(xyz, list) or len(xyz) != 3 or snapshot is None:
            return
        target = np.asarray(xyz, dtype=np.float64)
        eef = self._eef_position(snapshot)
        opening = self._gripper_opening(snapshot)
        if target.shape != (3,) or eef is None or opening is None or not np.isfinite(target).all():
            return
        distance = float(np.linalg.norm(target - eef))
        below_eef = float(eef[2] - target[2])
        if (
            opening > AIR_GRASP_MAX_OPENING_M
            or distance <= HELD_OBJECT_MAX_EEF_DISTANCE_M
            or below_eef < ANALYTIC_LIFT_MIN_M
        ):
            return
        self._gripper_hold_active = False
        self._held_object_grounding = None
        self._held_object_intent = None
        result["object_retention_lost"] = {
            "gripper_opening_m": round(opening, 6),
            "object_eef_distance_m": round(distance, 6),
            "object_below_eef_m": round(below_eef, 6),
            "instruction": "The task object is no longer held; re-ground and re-grasp it.",
        }

    def _enforce_pick_retention_check(self, name: str, arguments: dict[str, Any]) -> None:
        check = self._pick_retention_check
        if check is None:
            return
        if check.get("source") == "analytic_grasp" and not check.get("lift_completed"):
            if name in {"move_to", "move_pose"} and float(arguments.get("gripper", -1.0)) > 0.0:
                target = np.asarray(arguments.get("xyz"), dtype=np.float64)
                grasp = np.asarray(check.get("grasp_eef_pos"), dtype=np.float64)
                if (
                    target.shape == (3,)
                    and grasp.shape == (3,)
                    and np.isfinite(target).all()
                    and np.isfinite(grasp).all()
                    and float(np.linalg.norm(target[:2] - grasp[:2])) <= ANALYTIC_LIFT_MAX_XY_DRIFT_M
                    and float(target[2] - grasp[2]) >= ANALYTIC_LIFT_MIN_M
                ):
                    return
            raise InvalidVlaCommand(
                "analytic grasp verification pending: lift straight up by at least 4 cm with "
                "gripper=+1 before any release, rotation, VLA call, or transport"
            )
        if name == "vla_pick":
            raise InvalidVlaCommand(
                "pick retention verification is still pending; inspect view_driver_state, then "
                "release an air grasp or transport the visibly retained object"
            )
        if name in {"move_to", "move_pose"} and float(arguments.get("gripper", -1.0)) <= 0.0:
            raise InvalidVlaCommand(
                f"{name} rejected while pick retention verification is pending: keep gripper=+1 "
                "so the observation check cannot silently drop a possibly held object"
            )
        if name in {"rotate_wrist", "rotate_pitch"} and float(arguments.get("gripper", 1.0)) <= 0.0:
            raise InvalidVlaCommand(f"{name} rejected while pick retention verification is pending: keep gripper=+1")
        if name == "set_gripper" and float(arguments.get("gripper", -1.0)) <= 0.0:
            raise InvalidVlaCommand(
                "set_gripper(open) rejected while pick retention verification is pending; "
                "inspect view_driver_state first, then use release for a confirmed air grasp"
            )
        needs_observation = name == "release" or self._is_transport_command(name, arguments)
        if not needs_observation:
            return
        if check.get("assessment") == "air_likely" and not check.get("observation_seen"):
            raise InvalidVlaCommand(
                "transport rejected after vla_pick: final gripper opening "
                f"{float(check['final_gripper_opening']):.4f} m indicates a likely air grasp; "
                "call view_driver_state and verify wrist retention before transport"
            )
        if not check.get("observation_seen"):
            raise InvalidVlaCommand(
                "release or transport rejected until view_driver_state verifies the post-grasp wrist "
                "view and confirms whether the source location is empty"
            )
        if needs_observation and not check.get("source_check_completed"):
            raise InvalidVlaCommand(
                "release or transport requires a current high-resolution agentview text segment of "
                "the task target after lift to verify whether it left the grasp source"
            )
        if name != "release" and check.get("source_object_present"):
            raise InvalidVlaCommand(
                "transport rejected because the current target segment remains at the grasp source; "
                "release the empty gripper immediately"
            )
        if name != "release" and check.get("source_check_required"):
            raise InvalidVlaCommand(
                "air-likely transport requires a current high-resolution agentview text segment of "
                "the task target after lift to verify that it left the grasp source"
            )
        if name == "release" and not check.get("source_object_present"):
            raise InvalidVlaCommand(
                "release rejected because the target appears elevated above its source; transport it "
                "while holding gripper=+1 and release only at the grounded destination"
            )
        self._gripper_hold_active = True
        self._pick_retention_check = None

    def _enforce_gripper_hold(self, name: str, arguments: dict[str, Any]) -> None:
        if not self._gripper_hold_active or name == "release":
            return
        if name == "set_gripper" and float(arguments.get("gripper", -1.0)) <= 0.0:
            raise InvalidVlaCommand(
                "set_gripper(open) rejected while holding an object; use release only at the "
                "visually verified destination"
            )
        if name in {"move_to", "move_pose"} and float(arguments.get("gripper", -1.0)) <= 0.0:
            raise InvalidVlaCommand(
                f"{name} rejected while holding an object: gripper must be +1 to prevent a silent drop"
            )
        if name in {"rotate_wrist", "rotate_pitch"} and float(arguments.get("gripper", 1.0)) <= 0.0:
            raise InvalidVlaCommand(
                f"{name} rejected while holding an object: gripper must be +1 to prevent a silent drop"
            )

    def _enforce_release_at_destination(
        self,
        name: str,
        planner_input: ManipulationHighPolicyInput,
    ) -> None:
        if name != "release" or not self._gripper_hold_active:
            return
        # A pending post-pick check owns release semantics, including opening an
        # explicitly verified air grasp. Destination gating starts after transport.
        if self._pick_retention_check is not None:
            return
        current_step = self._step_for_input(planner_input)
        held = self._held_object_grounding
        if held is None or int(held.get("step", -1)) != current_step:
            raise InvalidVlaCommand(
                "release rejected while holding an object: first text-segment the held task object in "
                "the current high-resolution agentview so its live center is known"
            )
        held_xyz = np.asarray(held.get("world_xyz"), dtype=np.float64)
        if held_xyz.shape != (3,) or not np.isfinite(held_xyz).all():
            raise InvalidVlaCommand("release rejected because the live held-object grounding is invalid")
        candidates: list[tuple[float, float, dict[str, Any]]] = []
        for grounding in self._placement_groundings:
            raw_xyz = grounding.get("world_xyz")
            if not isinstance(raw_xyz, list) or len(raw_xyz) != 3:
                continue
            destination = np.asarray(raw_xyz, dtype=np.float64)
            if destination.shape != (3,) or not np.isfinite(destination).all():
                continue
            xy_error = float(np.linalg.norm(held_xyz[:2] - destination[:2]))
            top_z = float(destination[2])
            raw_max = grounding.get("world_max_xyz")
            if isinstance(raw_max, list) and len(raw_max) == 3:
                max_xyz = np.asarray(raw_max, dtype=np.float64)
                if np.isfinite(max_xyz).all():
                    top_z = max(top_z, float(max_xyz[2]))
            above = float(held_xyz[2] - top_z)
            candidates.append((xy_error, above, grounding))
        if not candidates:
            raise InvalidVlaCommand(
                "release rejected while holding an object: ground the destination in the current episode "
                "with an agentview/high segment or back_project before release"
            )
        xy_error, above, nearest = min(candidates, key=lambda item: item[0])
        if xy_error > RELEASE_TARGET_XY_TOL_M or above > RELEASE_TARGET_MAX_ABOVE_M:
            raise InvalidVlaCommand(
                "release rejected because the held-object center is not yet inside the grounded destination "
                f"region (nearest_xy_error={xy_error:.3f} m, object_above_destination={above:.3f} m, "
                f"destination_xyz={nearest['world_xyz']}); continue collision-safe transport/descent with "
                "gripper=+1, then re-segment the held object before release"
            )
    def _fallback_intent_owner(self, step: int) -> str | None:
        intent = self._held_object_intent
        if intent is None or int(intent.get("step", -1)) != step:
            return None
        return "held_object"

    def _runtime_grounding_context(
        self,
        planner_input: ManipulationHighPolicyInput,
    ) -> dict[str, Any] | None:
        context: dict[str, Any] = {}
        if self.config.vla_tool_contract == "single_chunk":
            readiness = self._single_chunk_pregrasp_readiness(planner_input)
            if readiness.get("grounding_xyz") is not None:
                context["single_chunk_pregrasp"] = self._json_safe(readiness)
        if not self._gripper_hold_active:
            return context or None
        context["holding"] = True
        held = self._held_object_grounding
        if held is None:
            return context
        current_step = self._step_for_input(planner_input)
        context["held_object"] = {
            **self._json_safe(held),
            "age_steps": current_step - int(held["step"]),
        }
        eef = self._eef_position(planner_input)
        if eef is not None:
            offset = np.asarray(held["object_from_eef_xyz"], dtype=np.float64)
            context["predicted_live_object_xyz"] = (eef + offset).round(6).tolist()
        return context

    @staticmethod
    def _is_transport_command(name: str, arguments: dict[str, Any]) -> bool:
        if name == "vla_doubled":
            return True
        if name == "vla_act":
            return str(arguments.get("skill") or "") == "doubled"
        if name == "set_gripper":
            return float(arguments.get("gripper", -1.0)) > 0.0
        if name in {"move_to", "move_pose"}:
            return float(arguments.get("gripper", -1.0)) > 0.0
        if name in {"rotate_wrist", "rotate_pitch"}:
            return float(arguments.get("gripper", 1.0)) > 0.0
        return False

    def _eef_z_gripper(self, planner_input: ManipulationHighPolicyInput) -> tuple[float, float]:
        eef = self._eef_position(planner_input)
        opening = self._gripper_opening(planner_input)
        if eef is None or opening is None:
            raise ValueError("VLA macros require explicit EEF position and gripper_opening_m telemetry")
        return float(eef[2]), opening

    def _select_tool_arm(self, name, arguments, planner_input) -> None:
        arms = tuple(planner_input.metadata.get("manipulation_capabilities", {}).get("arms", ()))
        if name not in ANALYTIC_PRIMITIVES or name in {"move_base", "navigate_to"}:
            return
        arm = arguments.get("arm")
        if len(arms) > 1 and arm not in arms:
            raise ValueError("A dual-arm primitive requires an explicit supported arm")
        if arm is not None and arm not in arms:
            raise ValueError(f"Unsupported arm: {arm!r}")
        self._selected_arm = arm if arm is not None else (arms[0] if len(arms) == 1 else None)
        accepted = planner_input.metadata.get("manipulation_capabilities", {}).get("primitive_parameters", {}).get(name)
        if self._selected_arm is not None and accepted is not None and "arm" in accepted:
            arguments["arm"] = self._selected_arm

    def _record_previous_result(
        self,
        result: dict[str, Any],
    ) -> None:
        if not isinstance(result, dict) or not result:
            return
        pending = self._pending_terminal_call or {}
        pending_arguments = pending.get("arguments")
        if (
            result.get("action") in {"move_to", "move_pose"}
            and pending.get("name") == result.get("action")
            and isinstance(pending_arguments, dict)
        ):
            for key in ("grounding_id", "grounding_stage"):
                if key in pending_arguments:
                    result.setdefault(key, pending_arguments[key])
        result_identity = hashlib.sha256(
            json.dumps(
                self._json_safe(result),
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        if result_identity == self._last_result_identity:
            return
        self._last_result_identity = result_identity
        action = str(result.get("action") or "")
        final_eef_pos = result.get("final_eef_pos")
        if isinstance(final_eef_pos, list) and len(final_eef_pos) == 3:
            final = np.asarray(final_eef_pos, dtype=np.float64)
            if final.shape == (3,) and np.isfinite(final).all():
                self._last_eef_pos = tuple(float(value) for value in final)
        if action == "release":
            self._gripper_hold_active = False
            self._pick_retention_check = None
            self._held_object_grounding = None
            self._held_object_intent = None
        elif action == "set_gripper" and self._grasp_macros_supported:
            closing = float(result.get("gripper", -1.0)) > 0.0
            was_holding = self._gripper_hold_active
            self._gripper_hold_active = closing
            if closing and not was_holding:
                self._held_object_grounding = None
                self._held_object_intent = None
                self._pick_retention_check = {
                    "source": "analytic_grasp",
                    "assessment": "unknown",
                    "final_gripper_opening": None,
                    "observation_seen": False,
                    "source_check_completed": False,
                    "lift_completed": False,
                    "grasp_eef_pos": list(self._last_eef_pos) if self._last_eef_pos is not None else None,
                    "source_xyz": self._grasp_source_xyz(),
                }
            elif not closing:
                self._pick_retention_check = None
                self._held_object_grounding = None
                self._held_object_intent = None
        if action in {"rotate_wrist", "rotate_pitch", "move_pose"} and self._gripper_hold_active:
            drift_raw = result.get("orientation_drift_rad")
            if drift_raw is None and action == "rotate_wrist":
                drift_raw = abs(float(result.get("final", 0.0)) - float(result.get("start", 0.0)))
            if drift_raw is None and action == "rotate_pitch":
                drift_raw = abs(float(result.get("final_pitch", 0.0)) - float(result.get("start_pitch", 0.0)))
            if drift_raw is not None and np.isfinite(float(drift_raw)):
                drift = abs(float(drift_raw))
                if drift >= HELD_OFFSET_INVALIDATION_ANGLE_RAD:
                    self._held_object_grounding = None
                    self._held_object_intent = None
                    result["held_object_grounding_invalidated"] = (
                        f"orientation changed by {drift:.3f} rad; re-ground the held object"
                    )
        check = self._pick_retention_check
        if action in {"move_to", "move_pose"} and check is not None and check.get("source") == "analytic_grasp":
            grasp_raw = check.get("grasp_eef_pos")
            final_raw = result.get("final_eef_pos")
            grasp = np.asarray(grasp_raw, dtype=np.float64) if isinstance(grasp_raw, list) else np.asarray([])
            final = np.asarray(final_raw, dtype=np.float64) if isinstance(final_raw, list) else np.asarray([])
            if (
                not check.get("lift_completed")
                and grasp.shape == (3,)
                and final.shape == (3,)
                and np.isfinite(grasp).all()
                and np.isfinite(final).all()
                and float(np.linalg.norm(final[:2] - grasp[:2])) <= ANALYTIC_LIFT_MAX_XY_DRIFT_M
                and float(final[2] - grasp[2]) >= ANALYTIC_LIFT_MIN_M
            ):
                check["lift_completed"] = True
                check["observation_seen"] = False
                result["analytic_lift_completed"] = True
        self._trace.append({"result": self._json_safe(result)})
        semantic_step = self._active_action_semantic_step
        event_sequence = self._active_action_event_sequence
        is_vla_chunk = (
            self._active_vla is not None
            and self._active_action_name == "vla_act"
            and result.get("action") == "vla_act"
        )
        if isinstance(event_sequence, int) and not is_vla_chunk:
            self._update_event(
                event_sequence,
                status="error" if result.get("error") else "ok",
                result=result,
            )
        self._record_event(
            "execution_result",
            str(result.get("action") or "primitive"),
            status="error" if result.get("error") else "ok",
            result=result,
            semantic_step=semantic_step,
        )
        if isinstance(event_sequence, int) and not is_vla_chunk:
            self._active_action_event_sequence = None
            self._active_action_semantic_step = None
            self._active_action_name = ""
        if result.get("action") in {"move_to", "move_pose"}:
            final = self._verified_grounded_final_pose(result)
            if final is not None:
                coarse = self._grasp_grounding.get("coarse_xyz")
                fine = self._grasp_grounding.get("fine_xyz")
                if (
                    result.get("grounding_stage") == "coarse_approach"
                    and self._grasp_grounding.get("coarse_grounded")
                    and not self._grasp_grounding.get("coarse_approached")
                    and isinstance(coarse, list)
                ):
                    coarse_point = np.asarray(coarse, dtype=np.float64)
                    xy_error = float(np.linalg.norm(final[:2] - coarse_point[:2]))
                    height = float(final[2] - coarse_point[2])
                    converged_tolerance = (
                        min(float(result.get("position_tolerance_m", 0.0)), 0.02)
                        if result.get("converged") and result.get("position_reached")
                        else 0.0
                    )
                    self._grasp_grounding["coarse_approach_attempt"] = self._json_safe(result)
                    if (
                        xy_error <= GROUNDING_XY_TOL_M
                        and COARSE_APPROACH_MIN_HEIGHT_M - converged_tolerance - 1e-6
                        <= height
                        <= COARSE_APPROACH_MAX_HEIGHT_M + converged_tolerance + 1e-6
                    ):
                        self._grasp_grounding["coarse_approached"] = True
                        self._grasp_grounding["coarse_approach"] = self._json_safe(result)
                elif (
                    result.get("grounding_stage") == "fine_correction"
                    and self._grasp_grounding.get("fine_grounded")
                    and not self._grasp_grounding.get("fine_corrected")
                    and isinstance(fine, list)
                ):
                    fine_point = np.asarray(fine, dtype=np.float64)
                    xy_error = float(np.linalg.norm(final[:2] - fine_point[:2]))
                    height = float(final[2] - fine_point[2])
                    converged_tolerance = (
                        min(float(result.get("position_tolerance_m", 0.0)), 0.02)
                        if result.get("converged") and result.get("position_reached")
                        else 0.0
                    )
                    self._grasp_grounding["fine_correction_attempt"] = self._json_safe(result)
                    single_chunk_reached = (
                        self.config.vla_tool_contract == "single_chunk"
                        and float(np.linalg.norm(final - fine_point))
                        <= SINGLE_CHUNK_PREGRASP_MAX_DISTANCE_M + converged_tolerance + 1e-6
                    )
                    macro_reached = (
                        xy_error <= FINE_CORRECTION_XY_TOL_M
                        and FINE_CORRECTION_MIN_HEIGHT_M - converged_tolerance - 1e-6
                        <= height
                        <= FINE_CORRECTION_MAX_HEIGHT_M + converged_tolerance + 1e-6
                    )
                    if single_chunk_reached or macro_reached:
                        self._grasp_grounding["fine_corrected"] = True
                        self._grasp_grounding["fine_correction"] = self._json_safe(result)
        if self._pick_recovery is not None and result.get("action") in {"move_to", "move_pose"}:
            final_dist = result.get("final_dist_m")
            final_pose = result.get("final_eef_pos")
            if (
                final_dist is not None
                and np.isfinite(float(final_dist))
                and float(final_dist) <= 0.05
                and isinstance(final_pose, list)
                and len(final_pose) == 3
                and np.isfinite(np.asarray(final_pose, dtype=np.float64)).all()
            ):
                self._pick_recovery["repositioned"] = True
                self._pick_recovery["reposition"] = self._json_safe(result)
                self._trace.append({"pick_recovery_repositioned": self._json_safe(result)})
        if bool(result.get("task_success")):
            self._write_task_memory(summary="environment success predicate reached")

    def _verified_grounded_final_pose(self, result: dict[str, Any]) -> np.ndarray | None:
        grounding_id = str(result.get("grounding_id") or "")
        grounding = self._coarse_groundings.get(grounding_id)
        if grounding is None:
            return None
        self._grasp_grounding = grounding
        final_dist = result.get("final_dist_m")
        final_pose = result.get("final_eef_pos")
        if (
            final_dist is None
            or not np.isfinite(float(final_dist))
            or float(final_dist) > 0.05
            or not isinstance(final_pose, list)
            or len(final_pose) != 3
        ):
            return None
        final = np.asarray(final_pose, dtype=np.float64)
        return final if final.shape == (3,) and np.isfinite(final).all() else None

    @staticmethod
    def _validate_vla_prompt(
        skill: str,
        raw_prompt: Any,
    ) -> str:
        prompt = str(raw_prompt or "").strip()
        if not prompt:
            raise InvalidVlaCommand(f"vla_{skill} requires a non-empty prompt")
        return prompt

    @staticmethod
    def _prompt_requests_post_grasp_action(prompt: str) -> bool:
        text = prompt.casefold()
        if re.search(
            r"\b(?:place|put|insert|carry|transport|deliver|release|drop)\b",
            text,
        ):
            return True
        return any(
            phrase in text
            for phrase in ("放入", "放到", "放在", "放置", "搬运", "运送", "释放", "松开", "插入")
        )
