"""HTTP host for Trajectory Studio viewing and annotation workspaces."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from urllib.parse import parse_qs, urlparse

from enactive.core.config.training_drafts import (
    TRAINING_DRAFT_SCOPES,
    is_standalone_offline_fit,
    relocate_training_draft,
    validate_training_draft,
)
from enactive.core.config.training_recipe import OFFLINE_ACTOR_CRITIC, runtime_recipe

from .annotation import (
    AnnotationValidationError,
    default_annotation_document,
    normalize_annotation_document,
    stamp_updated,
    validate_annotation_revision,
)
from .contract import STUDIO_SCHEMA_VERSION
from .materialize import materialize_lerobot_v3_episode
from .source import LeRobotStudioSource, StudioSource, close_video_readers
from .workspace import AnnotationRevisionConflict, AnnotationWorkspace


_CONFIG_FOLDERS = {
    "models": "models", "data": "data", "runtime": "runtime", "accelerate": "runtime/accelerate",
    "rl": "rl",
}
_CONFIG_KINDS = (*_CONFIG_FOLDERS, OFFLINE_ACTOR_CRITIC)
_LEGACY_OFFLINE = "bc_mc"


def _editor_kind(kind: str, config: dict[str, Any]) -> str:
    if kind not in {"runtime", OFFLINE_ACTOR_CRITIC, _LEGACY_OFFLINE}:
        return kind
    recipe = runtime_recipe(config)
    if recipe is not None:
        job_fields = config.keys() & {"rl_config", "prepare", "features", "output_dir", "objective", "critic_input_projection"}
        if job_fields:
            raise ValueError(f"A Runtime recipe cannot include legacy job fields: {', '.join(sorted(job_fields))}")
        return recipe
    if kind == "runtime":
        return kind
    if "runtime" in config or (
        kind != _LEGACY_OFFLINE and "rl_config" not in config and not is_standalone_offline_fit(config)
    ):
        raise ValueError(f"Expected runtime.recipe: {OFFLINE_ACTOR_CRITIC}")
    return OFFLINE_ACTOR_CRITIC


class TrajectoryStudio:
    def __init__(
        self,
        sources: list[StudioSource],
        *,
        annotation_workspace: AnnotationWorkspace | None = None,
        editable: bool | None = None,
        materialize_root: str | Path | None = None,
    ) -> None:
        if not sources:
            raise ValueError("Trajectory Studio requires at least one data source")
        self.sources = {source.id: source for source in sources}
        self.annotation_workspace = annotation_workspace
        self.editable = annotation_workspace is not None if editable is None else bool(editable)
        if self.editable and self.annotation_workspace is None:
            raise ValueError("Editable Trajectory Studio requires an annotation workspace")
        self.materialize_root = Path(materialize_root).expanduser().resolve() if materialize_root else None

    def catalog(self) -> dict[str, Any]:
        return {
            "schema_version": STUDIO_SCHEMA_VERSION,
            "editable": self.editable,
            "materializable": self.materialize_root is not None,
            "sources": [source.summary().to_dict() for source in self.sources.values()],
        }

    def source(self, source_id: str) -> StudioSource:
        try:
            return self.sources[source_id]
        except KeyError as exc:
            raise KeyError(f"Unknown source {source_id!r}") from exc

    def close(self) -> None:
        for source in self.sources.values():
            source.close()
        close_video_readers()

    def annotation(self, source_id: str, episode_index: int) -> dict[str, Any]:
        source = self.source(source_id)
        episode = source.episode(episode_index)
        document = None
        if self.annotation_workspace is not None:
            document = self.annotation_workspace.read(source.annotation_key(), episode.episode_id)
        if document is None:
            document = default_annotation_document(source_id, episode_index, episode)
        return normalize_annotation_document(
            document,
            source_id=source_id,
            episode_index=episode_index,
            episode=episode,
            read_legacy_version=True,
        )

    def save_annotation(
        self,
        source_id: str,
        episode_index: int,
        incoming: dict[str, Any],
    ) -> dict[str, Any]:
        if not self.editable or self.annotation_workspace is None:
            raise PermissionError("Trajectory Studio is running in read-only mode")
        source = self.source(source_id)
        episode = source.episode(episode_index)
        normalized = normalize_annotation_document(
            incoming,
            source_id=source_id,
            episode_index=episode_index,
            episode=episode,
        )
        return self.annotation_workspace.write(
            source.annotation_key(),
            episode.episode_id,
            stamp_updated(normalized),
            expected_revision=incoming.get("revision"),
        )

    def reset_annotation(
        self,
        source_id: str,
        episode_index: int,
        *,
        expected_revision: int,
    ) -> dict[str, Any]:
        if not self.editable or self.annotation_workspace is None:
            raise PermissionError("Trajectory Studio is running in read-only mode")
        source = self.source(source_id)
        episode = source.episode(episode_index)
        document = default_annotation_document(source_id, episode_index, episode)
        return self.annotation_workspace.write(
            source.annotation_key(),
            episode.episode_id,
            stamp_updated(document),
            expected_revision=expected_revision,
        )

    def materialize(
        self,
        source_id: str,
        episode_index: int,
        *,
        expected_revision: int,
    ) -> dict[str, Any]:
        if self.materialize_root is None:
            raise PermissionError("Dataset materialization is disabled")
        source = self.source(source_id)
        if not isinstance(source, LeRobotStudioSource):
            raise ValueError("Dataset materialization currently requires a LeRobot source")
        expected_revision = validate_annotation_revision(expected_revision)
        annotation = self.annotation(source_id, episode_index)
        if annotation["revision"] != expected_revision:
            raise AnnotationRevisionConflict(
                f"Materialization expected revision {expected_revision}, current revision is {annotation['revision']}"
            )
        destination = materialize_lerobot_v3_episode(
            source,
            episode_index,
            annotation,
            self.materialize_root,
        )
        return {"ok": True, "path": str(destination), "revision": annotation["revision"]}


class TrajectoryStudioServer(HTTPServer):
    def __init__(
        self,
        address: tuple[str, int],
        studio: TrajectoryStudio,
        *,
        max_workers: int = 12,
    ) -> None:
        self.studio = studio
        self.static_root = Path(__file__).resolve().parent / "static"
        self.repo_root = Path.cwd().resolve()
        self.max_workers = max(1, int(max_workers))
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="trajectory-studio-http",
        )
        super().__init__(address, _TrajectoryStudioHandler)

    def process_request(self, request, client_address) -> None:
        try:
            self._executor.submit(self._process_request, request, client_address)
        except RuntimeError:
            self.shutdown_request(request)

    def _process_request(self, request, client_address) -> None:
        try:
            self.finish_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)

    def server_close(self) -> None:
        super().server_close()
        self._executor.shutdown(wait=True)
        self.studio.close()


class _TrajectoryStudioHandler(BaseHTTPRequestHandler):
    server: TrajectoryStudioServer

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/health":
                self._json({"ok": True, "schema_version": STUDIO_SCHEMA_VERSION})
                return
            if parsed.path == "/api/catalog":
                self._json(self.server.studio.catalog())
                return
            if parsed.path == "/api/config/catalog":
                self._json(self._config_catalog())
                return
            if parsed.path == "/api/config/load":
                query = parse_qs(parsed.query)
                self._json(self._config_load(
                    _required(query, "kind"),
                    _required(query, "name"),
                    query.get("source", ["presets"])[0],
                    query.get("path", [None])[0],
                ))
                return
            if parsed.path in {"/api/annotation", "/api/annotation/export"}:
                query = parse_qs(parsed.query)
                source_id = _required(query, "source")
                episode_index = _integer(query, "episode", 0)
                document = self.server.studio.annotation(source_id, episode_index)
                headers = None
                if parsed.path.endswith("/export"):
                    source = self.server.studio.source(source_id)
                    episode_id = source.episode(episode_index).episode_id
                    headers = {
                        "Content-Disposition": f'attachment; filename="trajectory-annotation-{episode_id}.json"'
                    }
                self._json(document, headers=headers)
                return
            if parsed.path == "/api/episodes":
                query = parse_qs(parsed.query)
                source = self.server.studio.source(_required(query, "source"))
                payload = source.episodes(
                    offset=_integer(query, "offset", 0),
                    limit=_integer(query, "limit", 200),
                    query=_optional(query, "query", ""),
                )
                self._json(payload)
                return
            if parsed.path in {"/api/episode", "/api/export"}:
                query = parse_qs(parsed.query)
                source = self.server.studio.source(_required(query, "source"))
                episode = source.episode(_integer(query, "episode", 0)).to_dict()
                headers = None
                if parsed.path == "/api/export":
                    filename = f"trajectory-studio-{source.id}-{episode['episode_id']}.json"
                    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
                self._json(episode, headers=headers)
                return
            if parsed.path == "/api/frame":
                query = parse_qs(parsed.query)
                source = self.server.studio.source(_required(query, "source"))
                payload = source.frame(
                    _integer(query, "episode", 0),
                    _required(query, "camera"),
                    _integer(query, "frame", 0),
                )
                self._bytes(payload, content_type="image/jpeg", cache="no-store")
                return
            if parsed.path == "/api/video":
                query = parse_qs(parsed.query)
                source = self.server.studio.source(_required(query, "source"))
                path = source.video(
                    _integer(query, "episode", 0),
                    _required(query, "camera"),
                )
                self._range_file(path)
                return
            self._static(parsed.path)
        except AnnotationRevisionConflict as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.CONFLICT)
        except PermissionError as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.FORBIDDEN)
        except (AnnotationValidationError, FileNotFoundError, IndexError, KeyError, TypeError, ValueError) as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001
            self._json(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_PUT(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path != "/api/annotation":
                self._json({"ok": False, "error": "not found"}, status=HTTPStatus.NOT_FOUND)
                return
            query = parse_qs(parsed.query)
            document = self.server.studio.save_annotation(
                _required(query, "source"),
                _integer(query, "episode", 0),
                self._read_json(),
            )
            self._json(document)
        except AnnotationRevisionConflict as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.CONFLICT)
        except PermissionError as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.FORBIDDEN)
        except (AnnotationValidationError, FileNotFoundError, IndexError, KeyError, TypeError, ValueError) as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001
            self._json(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path in {"/api/config/save", "/api/config/validate", "/api/config/options"}:
                if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                    raise ValueError("Config requests require application/json")
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host"):
                    raise PermissionError("Config requests must use the Studio origin")
            if parsed.path == "/api/config/save":
                self._json(self._config_save(self._read_json()))
                return
            if parsed.path == "/api/config/validate":
                self._json(self._config_validate(self._read_json()))
                return
            if parsed.path == "/api/config/options":
                self._json(self._config_options(self._read_json()))
                return
            if parsed.path != "/api/materialize":
                self._json({"ok": False, "error": "not found"}, status=HTTPStatus.NOT_FOUND)
                return
            query = parse_qs(parsed.query)
            body = self._read_json()
            result = self.server.studio.materialize(
                _required(query, "source"),
                _integer(query, "episode", 0),
                expected_revision=body.get("revision"),
            )
            self._json(result)
        except AnnotationRevisionConflict as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.CONFLICT)
        except PermissionError as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.FORBIDDEN)
        except (AnnotationValidationError, FileNotFoundError, IndexError, KeyError, TypeError, ValueError) as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # noqa: BLE001
            self._json(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path != "/api/annotation":
                self._json({"ok": False, "error": "not found"}, status=HTTPStatus.NOT_FOUND)
                return
            query = parse_qs(parsed.query)
            document = self.server.studio.reset_annotation(
                _required(query, "source"),
                _integer(query, "episode", 0),
                expected_revision=_integer(query, "revision", 0),
            )
            self._json(document)
        except AnnotationRevisionConflict as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.CONFLICT)
        except PermissionError as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.FORBIDDEN)
        except (AnnotationValidationError, FileNotFoundError, IndexError, KeyError, TypeError, ValueError) as exc:
            self._json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def do_HEAD(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path != "/api/video":
                self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)
                return
            query = parse_qs(parsed.query)
            source = self.server.studio.source(_required(query, "source"))
            path = source.video(
                _integer(query, "episode", 0),
                _required(query, "camera"),
            )
            self._range_file(path, head_only=True)
        except (FileNotFoundError, IndexError, KeyError, TypeError, ValueError):
            self.send_error(HTTPStatus.BAD_REQUEST)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _static(self, request_path: str) -> None:
        relative = "index.html" if request_path in {"", "/"} else request_path.removeprefix("/")
        candidate = (self.server.static_root / relative).resolve()
        if not candidate.is_relative_to(self.server.static_root) or not candidate.is_file():
            self._json({"ok": False, "error": "not found"}, status=HTTPStatus.NOT_FOUND)
            return
        if candidate.name == "config-architecture.json":
            from enactive.core.config.schema import resolve_config_schema_options

            self._json(resolve_config_schema_options(json.loads(candidate.read_text(encoding="utf-8"))))
            return
        content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        cache = "public, max-age=31536000, immutable" if "/vendor/" in request_path else "no-cache"
        self._bytes(candidate.read_bytes(), content_type=content_type, cache=cache)

    def _config_catalog(self) -> dict[str, Any]:
        import yaml

        from enactive.core.config.presets import PresetResolver
        from enactive.core.config.yaml_io import parse_config_yaml

        model_aliases = PresetResolver(self.server.repo_root).aliases_by_path("models")
        kinds: dict[str, list[dict[str, Any]]] = {kind: [] for kind in _CONFIG_KINDS}
        for source, root, folders in (
            ("presets", self.server.repo_root / "scripts/configs", {**_CONFIG_FOLDERS, _LEGACY_OFFLINE: "rl/bc_mc"}),
            ("exports", self.server.repo_root / "outputs/config_studio", {kind: kind for kind in (*_CONFIG_FOLDERS, _LEGACY_OFFLINE)}),
        ):
            for folder_kind, folder in folders.items():
                directory = root / folder
                if not directory.resolve().is_relative_to(root.resolve()):
                    continue
                for path in sorted(directory.glob("*.yaml")):
                    # Catalog entries may not redirect reads outside their configured folder.
                    if path.is_symlink() or not path.is_file():
                        continue
                    entry: dict[str, Any] = {
                        "name": path.stem,
                        "path": str(path.relative_to(self.server.repo_root)),
                        "source": source,
                    }
                    kind = OFFLINE_ACTOR_CRITIC if folder_kind == _LEGACY_OFFLINE else folder_kind
                    if kind == "models" and source == "presets":
                        entry["aliases"] = model_aliases.get(path.resolve(), [])
                    try:
                        config = parse_config_yaml(path.read_text(encoding="utf-8"))
                        if not isinstance(config, dict):
                            raise ValueError("Configuration must be a mapping")
                        kind = _editor_kind(folder_kind, config)
                        if kind == OFFLINE_ACTOR_CRITIC and "recipe" not in config.get("runtime", {}):
                            entry["legacy"] = True
                        entry["config"] = config
                    except (OSError, ValueError, yaml.YAMLError) as exc:
                        entry["error"] = str(exc)
                    kinds[kind].append(entry)
        return {"kinds": kinds, "editable": self.server.studio.editable}

    def _config_entries(self, kind: str) -> list[dict[str, Any]]:
        kinds = self._config_catalog()["kinds"]
        if kind == _LEGACY_OFFLINE:
            return [entry for entry in kinds[OFFLINE_ACTOR_CRITIC] if entry.get("legacy")]
        return kinds.get(kind, [])

    def _config_load(self, kind: str, name: str, source: str = "presets", path: str | None = None) -> dict[str, Any]:
        matches = [entry for entry in self._config_entries(kind) if entry["name"] == name and entry["source"] == source
                   and (path is None or entry["path"] == path)]
        if not matches:
            raise FileNotFoundError(f"Unknown {kind} config: {name}")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous {kind} config: {name}; select its catalog path")
        entry = matches[0]
        if entry.get("error"):
            raise ValueError(entry["error"])
        return {"kind": kind, **entry}

    def _config_payload(self, payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        kind = str(payload.get("kind") or "models")
        if kind not in (*_CONFIG_KINDS, _LEGACY_OFFLINE):
            raise ValueError("Unsupported config kind")
        config = payload.get("config")
        if not isinstance(config, dict):
            raise ValueError("config must be a mapping")
        return kind, config

    def _config_validate(self, payload: dict[str, Any]) -> dict[str, Any]:
        from enactive.core.config.validation import ValidationIssue, ValidationReport, validate_config_bundle

        # Runtime validation can import configured Python prompt/extension modules.
        # Keep execution behind the same loopback-only mode as other editing APIs.
        if not self.server.studio.editable:
            raise PermissionError("Config validation requires the local editable Studio")
        kind, config = self._config_payload(payload)
        purpose = payload.get("purpose", "training")
        if purpose not in {"structure", "training"}:
            raise ValueError("Config validation purpose must be structure or training")
        try:
            editor = _editor_kind(kind, config)
            if editor in TRAINING_DRAFT_SCOPES:
                origin, output_kind = self._training_draft_paths(editor, config, payload)
                validate_training_draft(
                    editor, config, source_path=origin, destination_dir=self._config_output(output_kind), repo=self.server.repo_root,
                )
                return {"kind": kind, **ValidationReport(()).to_dict()}
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            issue = ValidationIssue("error", f"{kind}.config", kind, str(exc))
            return {"kind": kind, **ValidationReport((issue,)).to_dict()}
        if purpose == "structure" and kind == "models":
            from enactive.core.config.composition import model_source_composition_errors

            errors = model_source_composition_errors(config)
            return {
                "kind": kind, "purpose": purpose, "ok": not errors,
                "error_count": len(errors), "warning_count": 0,
                "issues": [
                    {"severity": "error", "code": "model.composition", "location": "model", "message": error}
                    for error in errors
                ],
            }
        scope = "model" if kind == "models" else kind
        training_yaml_sources = None
        if purpose == "training" and scope in {"model", "runtime"}:
            from enactive.core.config.environment import expand_config_environment

            config = expand_config_environment(config)
            training_yaml_sources = {scope: "Studio draft"}
        report = validate_config_bundle(
            **{f"{scope}_config": config},
            repo=self.server.repo_root,
            training_yaml_sources=training_yaml_sources,
        )
        return {"kind": kind, **report.to_dict()}

    def _config_options(self, payload: dict[str, Any]) -> dict[str, Any]:
        from enactive.core.config.schema import model_config_option_states, resolve_config_schema_options

        kind, config = self._config_payload(payload)
        if kind != "models":
            raise ValueError("Component option checks require model configuration")
        paths = payload.get("paths")
        if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
            raise ValueError("Option paths must be a list of editor field names")
        schema = resolve_config_schema_options(json.loads(
            (self.server.static_root / "config-architecture.json").read_text(encoding="utf-8"),
        ))
        return model_config_option_states(schema, config, paths)

    def _config_output(self, kind: str, filename: str = "") -> Path:
        root = self.server.repo_root / "outputs" / "config_studio"
        path = root / kind / filename
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Config output must stay inside outputs/config_studio")
        return path

    def _draft_origin(self, kind: str, payload: dict[str, Any]) -> Path:
        origin = payload.get("origin")
        if origin is None:
            return self._config_output(kind, "draft.yaml")
        # The client identifies a catalog entry, never a filesystem read target.
        for entry in self._config_entries(kind):
            if entry["path"] == origin:
                return self.server.repo_root / entry["path"]
        raise ValueError(f"Unknown {kind} draft origin: {origin}")

    def _training_draft_paths(self, editor: str, config: dict[str, Any], payload: dict[str, Any]) -> tuple[Path, str]:
        if editor == "rl":
            return self._draft_origin(editor, payload), editor
        legacy = "recipe" not in config.get("runtime", {})
        output_kind = _LEGACY_OFFLINE if legacy and ("runtime" not in config or payload["kind"] == _LEGACY_OFFLINE) else "runtime"
        if payload.get("origin") is None:
            return self._config_output(output_kind, "draft.yaml"), output_kind
        origin = self._draft_origin(OFFLINE_ACTOR_CRITIC, payload)
        if legacy and origin.parent.parent == self.server.repo_root / "outputs/config_studio":
            output_kind = origin.parent.name
        return origin, output_kind

    def _config_save(self, payload: dict[str, Any]) -> dict[str, Any]:
        import yaml

        if not self.server.studio.editable:
            raise PermissionError("Trajectory Studio is running in read-only mode")
        kind, config = self._config_payload(payload)
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(payload.get("name") or "")).strip(".-")[:120]
        if not name:
            raise ValueError("name is required")
        editor = _editor_kind(kind, config)
        legacy = editor == OFFLINE_ACTOR_CRITIC and "recipe" not in config.get("runtime", {})
        output_kind = kind
        if editor in TRAINING_DRAFT_SCOPES:
            origin, output_kind = self._training_draft_paths(editor, config, payload)
            config = relocate_training_draft(
                editor, config, source_path=origin, destination_dir=self._config_output(output_kind), repo=self.server.repo_root,
            )
        destination = self._config_output(output_kind, f"{name}.yaml")
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{name}.", dir=destination.parent)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return {
            "ok": True, "kind": kind if legacy and kind == _LEGACY_OFFLINE else editor, "name": name, "source": "exports",
            "config": config, **({"legacy": True} if legacy else {}),
            "path": str(destination.relative_to(self.server.repo_root)),
        }

    def _json(
        self,
        payload: Any,
        *,
        status: HTTPStatus = HTTPStatus.OK,
        headers: dict[str, str] | None = None,
    ) -> None:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send(
            data,
            status=status,
            content_type="application/json; charset=utf-8",
            cache="no-store",
            headers=headers,
        )

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length") from exc
        if length <= 0:
            raise ValueError("JSON request body is required")
        if length > 8 * 1024 * 1024:
            raise ValueError("Annotation request exceeds 8 MiB")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON request body must be an object")
        return payload

    def _bytes(self, payload: bytes, *, content_type: str, cache: str) -> None:
        self._send(payload, status=HTTPStatus.OK, content_type=content_type, cache=cache)

    def _range_file(self, path: Path, *, head_only: bool = False) -> None:
        size = path.stat().st_size
        try:
            start, end = _byte_range(self.headers.get("Range"), size)
        except ValueError:
            self.send_response(int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE))
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        partial = start != 0 or end != size - 1 or self.headers.get("Range") is not None
        status = HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK
        content_type = mimetypes.guess_type(path.name)[0] or "video/mp4"
        try:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "private, max-age=3600")
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if head_only:
                return
            remaining = end - start + 1
            with path.open("rb") as handle:
                handle.seek(start)
                while remaining:
                    chunk = handle.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _send(
        self,
        payload: bytes,
        *,
        status: HTTPStatus,
        content_type: str,
        cache: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        try:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", cache)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            return


def _required(query: dict[str, list[str]], key: str) -> str:
    value = _optional(query, key, "").strip()
    if not value:
        raise ValueError(f"Missing query parameter: {key}")
    return value


def _optional(query: dict[str, list[str]], key: str, default: str) -> str:
    values = query.get(key)
    return str(values[0]) if values else default


def _integer(query: dict[str, list[str]], key: str, default: int) -> int:
    return int(_optional(query, key, str(default)))


def _byte_range(header: str | None, size: int) -> tuple[int, int]:
    if size <= 0:
        raise ValueError("Video file is empty")
    if not header:
        return 0, size - 1
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if match is None or not any(match.groups()):
        raise ValueError(f"Unsupported Range header: {header!r}")
    start_text, end_text = match.groups()
    if not start_text:
        length = int(end_text)
        if length <= 0:
            raise ValueError(f"Invalid Range header: {header!r}")
        return max(0, size - length), size - 1
    start = int(start_text)
    end = min(int(end_text), size - 1) if end_text else size - 1
    if start >= size or end < start:
        raise ValueError(f"Range outside video: {header!r}")
    return start, end


__all__ = ["TrajectoryStudio", "TrajectoryStudioServer"]
