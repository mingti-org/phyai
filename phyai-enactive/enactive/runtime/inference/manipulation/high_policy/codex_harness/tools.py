"""Local Codex Harness tool dispatch and non-schema implementations."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from jsonschema import ValidationError, validate

from enactive.core.common.profiling import profiled
from enactive.runtime.inference.common.openai_responses import image_array_data_url

from ..contract import ManipulationHighPolicyInput


class CodexHarnessToolsMixin:
    """Execute local tools; prompt.py remains the sole schema owner."""

    @staticmethod
    def _supports_grasp_macros(planner_input: ManipulationHighPolicyInput) -> bool:
        capabilities = planner_input.metadata.get("manipulation_capabilities", {})
        poses = planner_input.metadata.get("eef_poses", {})
        return bool(capabilities.get("grasp_macros", False) and len(poses) == 1
                    and "gripper_opening_m" in next(iter(poses.values())))

    @classmethod
    def _tools_for_input(cls, planner_input: ManipulationHighPolicyInput, tools):
        """Bind shared tool schemas to native effector and parameter capabilities."""
        from ..contract import ARM_ANALYTIC_PRIMITIVES

        capabilities = planner_input.metadata.get("manipulation_capabilities", {})
        arms = tuple(capabilities.get("arms", ()))
        native_parameters = capabilities.get("primitive_parameters", {})
        gripper = capabilities.get("gripper_command")
        frame = planner_input.metadata.get("geometry_frame")
        result = copy.deepcopy(tools)
        if not cls._supports_grasp_macros(planner_input):
            result = [tool for tool in result if tool["name"] not in {"vla_pick", "vla_doubled"}]
        for tool in result:
            name, params = tool["name"], tool["parameters"]
            if "camera" in params["properties"]:
                params["properties"]["camera"]["enum"] = list(planner_input.rgb_views)
            accepted = native_parameters.get(name)
            if name in ARM_ANALYTIC_PRIMITIVES and arms and (accepted is None or "arm" in accepted):
                params["properties"]["arm"] = {"type": "string", "enum": list(arms),
                                                 "description": "Effector to command."}
                if len(arms) > 1:
                    params["required"] = [*params.get("required", []), "arm"]
            if accepted is not None:
                params["properties"] = {key: value for key, value in params["properties"].items()
                                         if key in accepted}
                params["required"] = [key for key in params.get("required", []) if key in accepted]
            if name in ARM_ANALYTIC_PRIMITIVES:
                if gripper is not None and "gripper" in params["properties"]:
                    params["properties"]["gripper"]["description"] = (
                        f"Native gripper command: {gripper['open']} open, {gripper['close']} close."
                    )
                if frame:
                    tool["description"] = tool["description"].replace("world", frame).replace("World", frame)
                    for spec in params["properties"].values():
                        if "description" in spec:
                            spec["description"] = spec["description"].replace("world", frame).replace("World", frame)
        return result

    def _validate_tool_call(self, name: str, arguments: dict[str, Any]) -> None:
        """Validate ordinary and program calls against the advertised client schema."""
        schema = next((tool["parameters"] for tool in self._tool_specs or ()
                       if tool["name"] == name), None)
        if schema is None:
            raise ValueError(f"Unavailable planner tool: {name}")
        try:
            json.dumps(arguments, allow_nan=False)
            validate(arguments, schema)
        except (TypeError, ValueError, ValidationError) as exc:
            message = exc.message if isinstance(exc, ValidationError) else str(exc)
            raise ValueError(f"Invalid {name} arguments: {message}") from exc

    @profiled("planner.local_tool")
    def _execute_local_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        planner_input: ManipulationHighPolicyInput,
    ) -> dict[str, Any]:
        if name == "read_text_file":
            return self._read_text_file(arguments)
        if name == "write_text_file":
            return self._write_text_file(arguments)
        if name == "list_dir":
            return self._list_dir(arguments)
        if name == "view_driver_state":
            result = self._view_driver_state(arguments)
            self._record_pick_retention_observation(result)
            return result
        if name == "view_camera_meta":
            return self._view_camera_meta(arguments, planner_input)
        if name == "back_project":
            source = self._observation_for_tool(arguments, planner_input)
            region_mode = arguments.get("row_range") is not None or arguments.get("col_range") is not None
            result = self._project_region(arguments, source) if region_mode else self._back_project(arguments, source)
            self._record_grounding(
                result,
                source,
                prompt=str(arguments.get("prompt") or ""),
            )
            self._record_held_object_fallback(result, source="back_project")
            if self._pick_recovery is not None and "error" not in result and "grounding_error" not in result:
                self._pick_recovery["grounded"] = True
                if result.get("camera") == "wrist":
                    self._pick_recovery["fine_grounded"] = True
                self._pick_recovery["grounding"] = self._json_safe(result)
                self._trace.append({"pick_recovery_grounded": self._json_safe(result)})
            return result
        if name == "segment":
            source = self._observation_for_tool(arguments, planner_input)
            result = self._segment(
                arguments,
                source,
            )
            self._record_grounding(
                result,
                source,
                prompt=str(arguments.get("prompt") or ""),
            )
            self._record_pick_source_observation(arguments, result)
            self._record_current_held_object_grounding(arguments, result)
            self._record_transport_loss_observation(arguments, result)
            if (
                self._pick_recovery is not None
                and result.get("found")
                and not result.get("error")
                and "grounding_error" not in result
            ):
                self._pick_recovery["grounded"] = True
                if result.get("camera") == "wrist":
                    self._pick_recovery["fine_grounded"] = True
                self._pick_recovery["grounding"] = self._json_safe(result)
            return result
        return {"error": f"unknown local planner tool: {name}"}

    def _resolve_text_path(self, raw_path: Any, *, write: bool = False) -> Path:
        output = self._episode_artifact_dir().resolve()
        path = Path(str(raw_path or ".")).expanduser()
        path = (path if path.is_absolute() else output / path).resolve()
        enabled = self._memory_read_roots()
        if not write and any(path == root or (root.is_dir() and root in path.parents)
                             for root in enabled):
            return path
        persistent_dirs = (self._task_memory_root(), self._reference_memory_root())
        in_persistent = any(root is not None and (path == root.resolve() or root.resolve() in path.parents)
                            for root in persistent_dirs)
        global_path = self._global_memory_path()
        in_persistent |= global_path is not None and path == global_path.resolve()
        if not in_persistent and (path == output or output in path.parents):
            return path
        raise ValueError("Path is outside this episode's output or enabled memory roots")

    def _read_text_file(self, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            path = self._resolve_text_path(arguments.get("path"))
        except ValueError as exc:
            return {"error": str(exc)}
        if not path.exists():
            return {"error": f"file not found: {path}"}
        if path.is_dir():
            return {"error": f"is a directory: {path}"}
        max_chars = min(40000, max(1, int(arguments.get("max_chars", 40000))))
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return {"error": str(exc)}
        shown = content[:max_chars]
        if len(content) > max_chars:
            shown += f"\n\n[TRUNCATED - file is {len(content)} chars, showed first {max_chars}]"
        return {"path": str(path), "size": len(content), "content": shown}

    def _write_text_file(self, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            path = self._resolve_text_path(arguments.get("path"), write=True)
        except ValueError as exc:
            return {"error": str(exc)}
        content = str(arguments.get("content") or "")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        except OSError as exc:
            return {"error": str(exc)}
        return {"path": str(path), "bytes_written": len(content.encode("utf-8"))}

    def _list_dir(self, arguments: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(arguments.get("path") or "").strip()
        try:
            path = self._resolve_text_path(raw_path)
        except ValueError as exc:
            return {"error": str(exc)}
        if not path.exists():
            return {"error": f"directory not found: {path}"}
        if not path.is_dir():
            return {"error": f"not a directory: {path}"}
        try:
            files = sorted(item.name for item in path.iterdir())
        except OSError as exc:
            return {"error": str(exc)}
        return {"path": str(path), "count": len(files), "files": files}

    def _view_driver_state(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self._driver_state_history:
            return {"error": "no state entries; env not ready"}
        raw_step = arguments.get("step")
        step = max(self._driver_state_history) if raw_step is None else int(raw_step)
        state = self._driver_state_history.get(step)
        if state is None:
            return {"error": f"step {step} not present in state trace"}
        result = copy.deepcopy(state)
        snapshot = self._observation_history.get(step)
        if snapshot is None:
            result["image_retention"] = "calibrated images are retained only for the latest five steps"
            return result
        attachments: list[dict[str, str]] = []
        available_images: list[str] = []
        selected_camera = arguments.get("camera")
        if selected_camera is not None and selected_camera not in snapshot.rgb_views:
            return {"error": f"Unknown camera: {selected_camera!r}"}
        view_names = ([selected_camera] if selected_camera is not None else self._observation_image_views(snapshot))
        for view_name in view_names:
            image = snapshot.rgb_views.get(view_name)
            if image is None or view_name in available_images:
                continue
            available_images.append(view_name)
            if (selected_camera is None or selected_camera == view_name) and len(attachments) < max(1, int(self.config.max_images)):
                attachments.append(
                    {
                        "label": f"view_driver_state step {step}: {view_name}",
                        "image_url": image_array_data_url(np.asarray(image)),
                    }
                )
        result["available_images"] = available_images
        result["_attached_images"] = attachments
        return result

    def _view_camera_meta(
        self,
        arguments: dict[str, Any],
        planner_input: ManipulationHighPolicyInput,
    ) -> dict[str, Any]:
        source = self._observation_for_tool(arguments, planner_input)
        _, _, view_name = self._resolve_perception_view(arguments, source)
        image = source.rgb_views.get(view_name)
        transform = source.camera_to_world_views.get(view_name)
        if view_name == "base" and transform is None:
            transform = source.camera_to_world
        if image is None or transform is None:
            return {"error": f"No calibration for camera {arguments.get('camera')!r}"}
        return {"camera": view_name, "step": self._step_for_input(source), "camera_meta": {
            "image_shape": list(np.asarray(image).shape[:2]),
            "pixel_to_world_transform": np.asarray(transform, dtype=np.float64).round(9).tolist(),
        }}

    def _episode_artifact_dir(self) -> Path:
        root = Path(self.config.artifact_dir).expanduser().resolve()
        episode = re.sub(r"[^a-zA-Z0-9._-]+", "_", self._episode_id).strip("_")
        return root / (episode[:120] or "episode")
