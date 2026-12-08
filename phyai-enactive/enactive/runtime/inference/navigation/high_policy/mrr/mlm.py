from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image

from enactive.runtime.inference.navigation.high_policy.config import CodexClientConfig, MRRConfig
from enactive.runtime.inference.common.openai_responses import (
    extract_responses_json,
    image_data_url,
    post_responses,
    resolve_endpoint_model_key,
)
from enactive.runtime.inference.navigation.high_policy.mrr.grid import CandidatePoint
from enactive.runtime.inference.navigation.high_policy.mrr.point_render import RenderedPath


@dataclass
class PlannerChoice:
    selected_candidate_id: str
    route_hint: str
    confidence: float
    reason: str = ""
    raw: dict | None = None


class MLLMPlannerProvider(Protocol):
    name: str

    def choose(
        self,
        *,
        instruction: str,
        candidates: list[CandidatePoint],
        topdown_image: Image.Image | None,
        path_images: list[Image.Image],
        current_image: Image.Image | None = None,
        rendered_paths: list[RenderedPath] | None = None,
        debug_dir: Path | None = None,
    ) -> PlannerChoice:
        ...


class HeuristicPlannerProvider:
    name = "heuristic"

    def choose(
        self,
        *,
        instruction,
        candidates,
        topdown_image=None,
        current_image=None,
        path_images=None,
        rendered_paths=None,
        debug_dir=None,
    ) -> PlannerChoice:
        del topdown_image, current_image, path_images, rendered_paths
        if not candidates:
            return PlannerChoice("", "Continue following the instruction.", 0.0, reason="no candidates")
        lowered = str(instruction or "").lower()
        selected = candidates[0]
        if "left" in lowered:
            selected = max(candidates, key=lambda c: c.xy[1])
        elif "right" in lowered:
            selected = min(candidates, key=lambda c: c.xy[1])
        hint = (
            f"Navigate toward {selected.candidate_id}; keep following the instruction and prefer the open route "
            f"described by this candidate."
        )
        return PlannerChoice(selected.candidate_id, hint, 0.45, reason=f"heuristic score={selected.score:.3f}")


class CodexPlannerProvider:
    """Codex-facing provider.

    Uses the local Codex CLI/auth to make an online MLLM choice.  The debug
    request is still written to disk for replay.  By default failures are hard
    errors so eval artifacts cannot silently become heuristic planner outputs.
    """

    name = "codex"

    def __init__(self, config: MRRConfig, *, client_config: CodexClientConfig):
        self.fallback = HeuristicPlannerProvider()
        self.response_path = config.codex_response_path
        self.strict = config.codex_strict
        self._last_error = ""
        self.responses_enabled = config.codex_responses_enabled
        self.exec_enabled = config.codex_exec_enabled
        self.timeout_s = config.codex_timeout_s
        self.model = config.codex_model
        self.reasoning_effort = config.codex_reasoning_effort
        self.max_stage2_images = config.codex_max_images
        self.max_images_per_path = config.codex_images_per_path
        self.max_output_tokens = config.codex_max_output_tokens
        self.client_config = client_config

    def choose(
        self,
        *,
        instruction,
        candidates,
        topdown_image=None,
        current_image=None,
        path_images=None,
        rendered_paths=None,
        debug_dir=None,
    ) -> PlannerChoice:
        request_path = None
        response_file = None
        schema_path = None
        stage1_path = None
        stage1_response_file = None
        image_paths: list[Path] = []
        if debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            request_path = debug_dir / "codex_planner_request.json"
            response_file = debug_dir / "codex_planner_response.json"
            schema_path = debug_dir / "codex_planner_schema.json"
            stage1_path = debug_dir / "codex_stage1_environment_request.json"
            stage1_response_file = debug_dir / "codex_stage1_environment_response.json"
            payload = {
                "instruction": instruction,
                "candidates": [
                    _candidate_payload(c)
                    for c in candidates
                ],
                "candidate_image_order": [c.candidate_id for c in candidates],
                "rendered_paths": _rendered_paths_payload(rendered_paths or []),
                "expected_response": {
                    "selected_candidate": "F1",
                    "route_hint": "short next-step navigation instruction for the VLM local planner",
                    "confidence": 0.0,
                    "reason": "why this candidate best matches the instruction",
                },
                "bridge_note": (
                    "This file is the Codex slow-planner request. eval_sim will "
                    "call the configured Codex MLLM provider. Attached images are topdown "
                    "map first, current RGB second when present, then sampled candidate "
                    "evidence per candidate_image_order entry. For each candidate, the "
                    "first sampled image is a 2D frontier/A* path map and later images "
                    "are visual evidence frames for that candidate."
                ),
            }
            request_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            stage1_path.write_text(
                json.dumps(
                    {
                        "instruction": instruction,
                        "task": (
                            "Stage1 self-perception environment enhancement from the 3D top-down map "
                            "and accompanying language instruction."
                        ),
                        "expected_response": {
                            "location": "brief current location description",
                            "relationship": "nearby object and topology relationships",
                            "possible_directions": ["front", "front-right"],
                            "reasoning": "concise environment understanding for navigation planning",
                        },
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            if topdown_image is not None:
                topdown_path = debug_dir / "codex_topdown.png"
                topdown_image.save(topdown_path)
                image_paths.append(topdown_path)
            if current_image is not None:
                current_path = debug_dir / "codex_current_rgb.png"
                current_image.save(current_path)
                image_paths.append(current_path)
            if rendered_paths:
                for rendered_path in rendered_paths:
                    selected_images = _sample_path_images(
                        rendered_path.images,
                        max_images=self.max_images_per_path,
                    )
                    for idx, image in selected_images:
                        image_path = debug_dir / f"codex_path_{rendered_path.candidate_id}_{idx:02d}.png"
                        image.save(image_path)
                        image_paths.append(image_path)
            else:
                for idx, image in enumerate(path_images or []):
                    image_path = debug_dir / f"codex_path_image_{idx:02d}.png"
                    image.save(image_path)
                    image_paths.append(image_path)
            schema_path.write_text(json.dumps(_codex_response_schema(candidates), indent=2), encoding="utf-8")

        if self.response_path and Path(self.response_path).exists():
            raw = json.loads(Path(self.response_path).read_text(encoding="utf-8"))
            selected = str(
                raw.get("selected_candidate")
                or raw.get("selected_candidate_id")
                or raw.get("selected_waypoint")
                or raw.get("Selected waypoint")
                or ""
            ).strip()
            if selected:
                return PlannerChoice(
                    selected,
                    str(raw.get("route_hint") or ""),
                    float(raw.get("confidence", 0.5)),
                    reason=str(raw.get("reasoning") or raw.get("reason") or "external codex response"),
                    raw=raw,
                )

        if self.responses_enabled and request_path is not None and response_file is not None:
            stage1 = None
            if stage1_path is not None and stage1_response_file is not None and image_paths:
                stage1 = self._run_stage1_environment(
                    request_path=stage1_path,
                    response_file=stage1_response_file,
                    topdown_image_path=image_paths[0],
                )
            choice = self._choose_with_responses_api(
                request_path=request_path,
                response_file=response_file,
                image_paths=image_paths,
                candidates=candidates,
                stage1_environment=stage1,
            )
            if choice is not None:
                return choice
            if self.strict and not self.exec_enabled:
                self._raise_no_choice(debug_dir)
        if self.exec_enabled and request_path is not None and response_file is not None and schema_path is not None:
            choice = self._choose_with_codex_exec(
                request_path=request_path,
                response_file=response_file,
                schema_path=schema_path,
                image_paths=image_paths,
                candidates=candidates,
            )
            if choice is not None:
                return choice
        if self.strict:
            self._raise_no_choice(debug_dir)
        return self.fallback.choose(
            instruction=instruction,
            candidates=candidates,
            topdown_image=topdown_image,
            path_images=path_images or [],
            rendered_paths=rendered_paths,
            debug_dir=debug_dir,
        )

    def _raise_no_choice(self, debug_dir: Path | None) -> None:
        detail = self._last_error.strip() or "Codex planner did not return a valid choice."
        if debug_dir is not None:
            detail = f"{detail} Debug dir: {debug_dir}"
        raise RuntimeError(detail)

    def _choose_with_responses_api(
        self,
        *,
        request_path: Path,
        response_file: Path,
        image_paths: list[Path],
        candidates: list[CandidatePoint],
        stage1_environment: dict | None = None,
    ) -> PlannerChoice | None:
        try:
            endpoint, model, api_key = self._responses_endpoint_model_key()
            content = [
                {
                    "type": "input_text",
                    "text": _build_codex_stage2_prompt(request_path.resolve(), stage1_environment=stage1_environment),
                }
            ]
            for image_path in image_paths[: max(1, self.max_stage2_images)]:
                content.append({"type": "input_image", "image_url": image_data_url(image_path)})
            raw_response = self._responses_call(
                endpoint=endpoint,
                model=model,
                api_key=api_key,
                content=content,
                schema=_codex_response_schema(candidates),
                schema_name="enactive_high_policy_choice",
            )
            (request_path.parent / "codex_responses_raw.json").write_text(
                json.dumps(raw_response, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            raw = extract_responses_json(raw_response)
            response_file.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
            return _choice_from_raw(raw, candidates, default_reason="codex responses")
        except Exception as exc:
            error_text = str(exc)
            self._last_error = error_text
            (request_path.parent / "codex_responses_error.txt").write_text(error_text, encoding="utf-8")
            return None

    def _run_stage1_environment(
        self,
        *,
        request_path: Path,
        response_file: Path,
        topdown_image_path: Path,
    ) -> dict | None:
        try:
            endpoint, model, api_key = self._responses_endpoint_model_key()
            content = [
                {"type": "input_text", "text": _build_codex_stage1_prompt(request_path.resolve())},
                {"type": "input_image", "image_url": image_data_url(topdown_image_path)},
            ]
            raw_response = self._responses_call(
                endpoint=endpoint,
                model=model,
                api_key=api_key,
                content=content,
                schema=_codex_stage1_schema(),
                schema_name="enactive_high_policy_environment",
            )
            (request_path.parent / "codex_stage1_environment_raw.json").write_text(
                json.dumps(raw_response, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            raw = extract_responses_json(raw_response)
            response_file.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
            return raw
        except Exception as exc:
            error_text = str(exc)
            self._last_error = error_text
            (request_path.parent / "codex_stage1_environment_error.txt").write_text(error_text, encoding="utf-8")
            if self.strict:
                raise RuntimeError(error_text)
            return None

    def _responses_endpoint_model_key(self) -> tuple[str, str, str]:
        return resolve_endpoint_model_key(self.model, self.client_config)

    def _responses_call(
        self,
        *,
        endpoint: str,
        model: str,
        api_key: str,
        content: list[dict],
        schema: dict,
        schema_name: str,
    ) -> dict:
        return post_responses(
            endpoint=endpoint,
            model=model,
            api_key=api_key,
            content=content,
            schema=schema,
            schema_name=schema_name,
            max_output_tokens=self.max_output_tokens,
            reasoning_effort=self.reasoning_effort,
            timeout_s=self.timeout_s,
        )

    def _choose_with_codex_exec(
        self,
        *,
        request_path: Path,
        response_file: Path,
        schema_path: Path,
        image_paths: list[Path],
        candidates: list[CandidatePoint],
    ) -> PlannerChoice | None:
        prompt = _build_codex_prompt(request_path.resolve())
        response_file = response_file.resolve()
        schema_path = schema_path.resolve()
        cmd = [
            "codex",
            "exec",
            "--skip-git-repo-check",
            "-C",
            str(Path.cwd()),
            "-s",
            "read-only",
            "--output-schema",
            str(schema_path),
            "-o",
            str(response_file),
        ]
        if self.model:
            cmd.extend(["-m", self.model])
        for image_path in image_paths[:5]:
            cmd.extend(["-i", str(image_path.resolve())])
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=max(1.0, self.timeout_s),
                check=False,
            )
            (request_path.parent / "codex_exec_stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
            (request_path.parent / "codex_exec_stderr.txt").write_text(proc.stderr or "", encoding="utf-8")
            if proc.returncode != 0:
                self._last_error = f"codex exec failed with return code {proc.returncode}: {proc.stderr}"
                return None
            if not response_file.exists():
                self._last_error = f"codex exec did not write response file {response_file}"
                return None
            raw = _load_json_response(response_file)
            return _choice_from_raw(raw, candidates, default_reason="codex exec")
        except Exception as exc:
            self._last_error = str(exc)
            (request_path.parent / "codex_exec_error.txt").write_text(self._last_error, encoding="utf-8")
            return None


def build_mllm_provider(
    config: MRRConfig,
    *,
    client_config: CodexClientConfig,
) -> MLLMPlannerProvider:
    resolved = config.mllm_provider
    if resolved in {"", "heuristic", "rule", "rules"}:
        return HeuristicPlannerProvider()
    if resolved in {"codex", "online_codex"}:
        return CodexPlannerProvider(config, client_config=client_config)
    raise ValueError(f"Unsupported high policy MLLM provider {resolved!r}")


def _codex_response_schema(candidates: list[CandidatePoint] | None = None) -> dict:
    candidate_ids = [c.candidate_id for c in candidates or []]
    selected_schema: dict = {"type": "string"}
    if candidate_ids:
        selected_schema["enum"] = candidate_ids
    return {
        "type": "object",
        "properties": {
            "selected_waypoint": selected_schema,
            "route_hint": {"type": "string"},
            "confidence": {"type": "number"},
            "reasoning": {"type": "string"},
        },
        "required": [
            "selected_waypoint",
            "route_hint",
            "confidence",
            "reasoning",
        ],
        "additionalProperties": False,
    }


def _codex_stage1_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "location": {"type": "string"},
            "relationship": {"type": "string"},
            "possible_directions": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": [
                        "right",
                        "front-right",
                        "front",
                        "front-left",
                        "left",
                        "back-left",
                        "back",
                        "back-right",
                    ],
                },
            },
            "reasoning": {"type": "string"},
        },
        "required": [
            "location",
            "relationship",
            "possible_directions",
            "reasoning",
        ],
        "additionalProperties": False,
    }


def _build_codex_stage1_prompt(request_path: Path) -> str:
    request = _read_prompt_json(request_path)
    return (
        "Task: You are an Environment Understanding Assistant. Analyze the 3D Top-Down map "
        "and the accompanying language instruction. Summarize the environment information "
        "for navigation planning.\n"
        "Input: [3D Top-Down Map, Language Instruction]\n"
        "Constraints:\n"
        "- Extract key spatial information, focusing on Location, Relationship, and Possible directions.\n"
        "- Keep the output concise and structured.\n"
        "- Do not evaluate frontier paths in Stage1; path selection happens in Stage2.\n"
        "- The request JSON is embedded below; do not assume you can access local files.\n"
        f"Request JSON:\n{request}\n"
        "Return only JSON matching the schema: location, relationship, possible_directions, reasoning."
    )


def _build_codex_stage2_prompt(request_path: Path, *, stage1_environment: dict | None = None) -> str:
    request = _read_prompt_json(request_path)
    stage1_text = ""
    if stage1_environment:
        stage1_text = "\nStage1 environment summary JSON:\n" + json.dumps(
            stage1_environment,
            ensure_ascii=False,
            indent=2,
        )
    return (
        "Task: You are a Navigation Planner Assistant. Analyze the images of each waypoint "
        "(Frontier 1, Frontier 2, Frontier 3, etc.) and select the most suitable waypoint "
        "for the agent to proceed. Provide clear reasoning for your choice based on visual cues "
        "such as corridor alignment, furniture arrangement, and spatial orientation.\n"
        "Input: [Waypoint Images for Frontier 1, Frontier 2, Frontier 3, ...]\n"
        "The attached images are ordered as: first the 2D frontier/A* top-down map, second the "
        "current real RGB observation if present, then grouped candidate evidence sampled per "
        "frontier path. For each frontier, the first sampled image is a 2D path map and later "
        "images are visual evidence frames associated with that path. The request JSON "
        "records rendered_paths with candidate id, pose list, and image order. The request JSON "
        "is embedded below; do not assume you can access local files.\n"
        f"Planning request JSON:\n{request}\n"
        f"{stage1_text}\n"
        "Constraints:\n"
        "- Evaluate each frontier marked in the images.\n"
        "- Explicitly explain why the selected waypoint has the highest probability.\n"
        "- Keep reasoning concise, 2-3 sentences max.\n"
        "- Do not suggest waypoints not shown in the images.\n"
        "- selected_waypoint must be exactly one candidate id from the JSON candidates list, such as F1 or F2.\n"
        "- Never answer with a color name like red/blue/green.\n"
        "- route_hint is the exact short natural-language <Instruction> to give the VLM local planner next; "
        "it should operationalize the selected waypoint without mentioning candidate ids, confidence, "
        "coordinates, dx/dy, or implementation/debug text.\n"
        "Return only JSON matching the schema: selected_waypoint, route_hint, confidence, reasoning."
    )


def _build_codex_prompt(request_path: Path) -> str:
    return _build_codex_stage2_prompt(request_path, stage1_environment=None)


def _read_prompt_json(path: Path) -> str:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return path.read_text(encoding="utf-8")
    return json.dumps(raw, ensure_ascii=False, indent=2)


def _rendered_paths_payload(rendered_paths: list[RenderedPath]) -> list[dict]:
    payload = []
    for rendered_path in rendered_paths:
        poses = [
            (float(x), float(y), float(yaw))
            for x, y, yaw in rendered_path.poses
        ]
        overall_bearing = None
        first_segment_bearing = None
        path_distance_m = 0.0
        if poses:
            overall_bearing = _normalize_bearing(np_degrees_atan2(poses[-1][1], poses[-1][0]))
        for prev, cur in zip(poses, poses[1:], strict=False):
            dx = float(cur[0] - prev[0])
            dy = float(cur[1] - prev[1])
            segment_len = float((dx * dx + dy * dy) ** 0.5)
            path_distance_m += segment_len
            if first_segment_bearing is None and segment_len > 1e-4:
                first_segment_bearing = _normalize_bearing(np_degrees_atan2(dy, dx))
        payload.append(
            {
                "candidate_id": rendered_path.candidate_id,
                "num_images": len(rendered_path.images),
                "valid_ratios": [
                    float(x)
                    for x in (rendered_path.valid_ratios or [])
                ],
                "poses_xyyaw": [[x, y, yaw] for x, y, yaw in poses],
                "path_distance_m": round(path_distance_m, 3),
                "first_segment_bearing_deg": first_segment_bearing,
                "first_segment_direction_label": (
                    _direction_label(first_segment_bearing)
                    if first_segment_bearing is not None
                    else None
                ),
                "overall_bearing_deg": overall_bearing,
                "overall_direction_label": (
                    _direction_label(overall_bearing)
                    if overall_bearing is not None
                    else None
                ),
                "image_order_hint": [
                    (
                        f"codex_path_{rendered_path.candidate_id}_{idx:02d}.png"
                        + (" (2D frontier/A* path map)" if idx == 0 else " (visual evidence frame)")
                    )
                    for idx in range(len(rendered_path.images))
                ],
            }
        )
    return payload


def _candidate_payload(candidate: CandidatePoint) -> dict:
    x = float(candidate.xy[0])
    y = float(candidate.xy[1])
    bearing = float(np_degrees_atan2(y, x))
    return {
        "id": candidate.candidate_id,
        "xy": [x, y],
        "bearing_deg": bearing,
        "direction_label": _direction_label(bearing),
        "score": float(candidate.score),
        "score_interpretation": "weak frontier geometry heuristic; not a success probability",
        "reason": candidate.reason,
    }


def np_degrees_atan2(y: float, x: float) -> float:
    import math

    return math.degrees(math.atan2(y, x))


def _normalize_bearing(bearing_deg: float) -> float:
    return (float(bearing_deg) + 180.0) % 360.0 - 180.0


def _direction_label(bearing_deg: float) -> str:
    # Grid convention used by LingBot map artifacts: +x right, +y forward-ish.
    angle = (float(bearing_deg) + 360.0) % 360.0
    if angle >= 337.5 or angle < 22.5:
        return "right"
    if angle < 67.5:
        return "front-right"
    if angle < 112.5:
        return "front"
    if angle < 157.5:
        return "front-left"
    if angle < 202.5:
        return "left"
    if angle < 247.5:
        return "back-left"
    if angle < 292.5:
        return "back"
    return "back-right"


def _choice_from_raw(raw: dict, candidates: list[CandidatePoint], *, default_reason: str) -> PlannerChoice | None:
    selected = str(
        raw.get("selected_candidate")
        or raw.get("selected_candidate_id")
        or raw.get("selected_waypoint")
        or raw.get("Selected waypoint")
        or ""
    ).strip()
    selected = _normalize_selected_candidate(selected, candidates)
    valid_ids = {c.candidate_id for c in candidates}
    if selected not in valid_ids:
        return None
    return PlannerChoice(
        selected,
        str(raw.get("route_hint") or ""),
        float(raw.get("confidence", 0.5)),
        reason=str(raw.get("reasoning") or raw.get("reason") or default_reason),
        raw=raw,
    )


def _normalize_selected_candidate(selected: str, candidates: list[CandidatePoint]) -> str:
    if selected in {c.candidate_id for c in candidates}:
        return selected
    color_to_index = {
        "red": 0,
        "blue": 1,
        "green": 2,
        "yellow": 3,
        "orange": 3,
        "purple": 4,
    }
    idx = color_to_index.get(selected.strip().lower())
    if idx is not None and 0 <= idx < len(candidates):
        return candidates[idx].candidate_id
    return selected


def _load_json_response(path: Path) -> dict:
    text = path.read_text(encoding="utf-8").strip()
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        raw = json.loads(text[start : end + 1])
    if not isinstance(raw, dict):
        raise ValueError(f"Codex response must be an object, got {type(raw).__name__}")
    return raw


def _sample_path_images(images: list[Image.Image], *, max_images: int) -> list[tuple[int, Image.Image]]:
    if max_images <= 0 or len(images) <= max_images:
        return list(enumerate(images))
    if max_images == 1:
        return [(0, images[0])]
    indices = sorted({round(i * (len(images) - 1) / (max_images - 1)) for i in range(max_images)})
    return [(int(idx), images[int(idx)]) for idx in indices]
