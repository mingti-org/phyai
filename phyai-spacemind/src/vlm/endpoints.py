"""Which server each role talks to, in one place.

Resolved per call, first match wins: ``QWEN_<ROLE>_URL`` (comma-separated for replicas), then
the ``roles:`` table of the servers file (``$STORM_SERVERS``, else ``configs/servers.yaml``;
``configs/servers.example.yaml`` is the layout this project was measured on), then
:data:`ROLES`. ``QWEN_<ROLE>_IMAGE_SIDE`` overrides a role's picture size (:data:`IMAGE_SIDES`).

A role may be spread over several identical servers -- :func:`client_for` returns a
:class:`ReplicatedClient` the moment a role resolves to more than one URL.
"""

from __future__ import annotations

import contextlib
import inspect
import itertools
import math
import os
import threading
from typing import Any, Dict, List, Optional, Sequence

from .client import (
    DEFAULT_ENABLE_THINKING,
    QwenClient,
    VlmReply,
    parse_bool_env,
    resolve_api_key,
    resolve_provider,
)

#: role -> the servers it uses when neither the environment nor the servers file names one:
#: the executor on one server, everything else sharing a second.
ROLES: Dict[str, List[str]] = {
    "executor": ["http://127.0.0.1:8082/v1"],
    "planner": ["http://127.0.0.1:8081/v1"],
    "monitor": ["http://127.0.0.1:8081/v1"],
    "memory": ["http://127.0.0.1:8081/v1"],
}

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_LOADED_DOTENV: Optional[str] = None


def load_dotenv(path: Optional[str] = None, *, override: bool = False) -> Optional[str]:
    """Load key=value (or ``export key=value``) pairs from ``.env`` without overriding shell env."""
    global _LOADED_DOTENV
    if path is None:
        if os.environ.get("SPACEMIND_SKIP_DOTENV", "").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            return None
        path = os.environ.get("SPACEMIND_ENV_FILE") or os.path.join(ROOT, ".env")
        if _LOADED_DOTENV == path:
            return path if os.path.isfile(path) else None
    if not path or not os.path.isfile(path):
        if path == (os.environ.get("SPACEMIND_ENV_FILE") or os.path.join(ROOT, ".env")):
            _LOADED_DOTENV = path
        return None
    with open(path, encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if override:
                os.environ[key] = value
            else:
                os.environ.setdefault(key, value)
    if path == (os.environ.get("SPACEMIND_ENV_FILE") or os.path.join(ROOT, ".env")):
        _LOADED_DOTENV = path
    return path


def _servers_config() -> Dict[str, object]:
    """The parsed YAML document of the servers file, or ``{}`` when there is none."""
    path = os.environ.get("STORM_SERVERS") or os.path.join(
        ROOT, "configs", "servers.yaml"
    )
    if not os.path.exists(path):
        return {}
    import yaml

    return dict(yaml.safe_load(open(path)) or {})


def servers_file() -> Dict[str, List[str]]:
    """The ``roles:`` table of the servers file, or ``{}`` when there is none."""
    roles = _servers_config().get("roles") or {}
    return {
        role: [urls] if isinstance(urls, str) else list(urls)
        for role, urls in roles.items()
    }


#: Default per-role thinking policy when thinking mode is enabled:
#: deep thinking for planner & executor action proposals; fast non-thinking for monitor & memory.
ROLE_DEFAULT_THINKING: Dict[str, bool] = {
    "planner": True,
    "executor": True,
    "monitor": False,
    "memory": False,
}

#: Default per-subcall thinking overrides inside executor (locate 2D boxes & motion supervision).
SUBCALL_DEFAULT_THINKING: Dict[str, bool] = {
    "QWEN_LOCATE_THINKING": False,
    "QWEN_SUPERVISE_THINKING": False,
}


def thinking_var(role: str) -> str:
    """The environment variable that overrides ``role``'s thinking mode."""
    return "QWEN_{}_THINKING".format(role.upper())


def thinking_for(role: str) -> bool:
    """Whether ``role`` uses model thinking mode.

    Precedence: ``QWEN_<ROLE>_THINKING`` -> global ``QWEN_ENABLE_THINKING`` -> ``servers.yaml``
    -> recommended per-role defaults (planner/executor ON, monitor/memory OFF).
    """
    load_dotenv()
    role_default = ROLE_DEFAULT_THINKING.get(role, DEFAULT_ENABLE_THINKING)
    if os.environ.get(thinking_var(role)):
        return parse_bool_env(thinking_var(role), role_default)
    if os.environ.get("QWEN_ENABLE_THINKING"):
        global_on = parse_bool_env("QWEN_ENABLE_THINKING", DEFAULT_ENABLE_THINKING)
        return role_default if global_on else False
    cfg = _servers_config()
    if "enable_thinking" in cfg and cfg["enable_thinking"] is not None:
        return role_default if bool(cfg["enable_thinking"]) else False
    return role_default


def optional_thinking_override(env_name: str) -> Optional[bool]:
    """Return an explicit or default per-subcall thinking override for ``env_name``."""
    load_dotenv()
    raw = os.environ.get(env_name)
    if raw is not None and raw.strip():
        return parse_bool_env(env_name, DEFAULT_ENABLE_THINKING)
    return SUBCALL_DEFAULT_THINKING.get(env_name)


def thinking_call_kwargs(client, env_name: str) -> Dict[str, bool]:
    """Build optional ``{"enable_thinking": ...}`` kwargs when ``env_name`` is set and supported."""
    override = optional_thinking_override(env_name)
    if override is None:
        return {}
    fn = getattr(client, "ask_json", None)
    if fn is None:
        return {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    if "enable_thinking" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return {"enable_thinking": override}
    return {}


def image_label_kwargs(client, labels: Sequence[str]) -> Dict[str, Any]:
    """Build optional ``{"image_labels": [...]}`` kwargs when ``client.ask_json`` supports it."""
    if not labels:
        return {}
    fn = getattr(client, "ask_json", None)
    if fn is None:
        return {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    if "image_labels" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return {"image_labels": [str(lb) for lb in labels]}
    return {}


#: role -> how big a picture it sends, on the longest side.
IMAGE_SIDES: Dict[str, int] = {
    "executor": 512,
    "planner": 768,  # the one role above 512
    "monitor": 512,
    "memory": 512,
}


def env_var(role: str) -> str:
    """The environment variable that overrides ``role``'s URL (or its comma-separated URLs)."""
    return "QWEN_{}_URL".format(role.upper())


def image_side_var(role: str) -> str:
    """The environment variable that overrides ``role``'s picture size."""
    return "QWEN_{}_IMAGE_SIDE".format(role.upper())


def image_side_for(role: str) -> int:
    """How big a picture ``role`` sends, the environment winning over the table above."""
    if role not in IMAGE_SIDES:
        raise KeyError(
            "no such role {!r}; this project has {}".format(
                role, ", ".join(sorted(IMAGE_SIDES))
            )
        )
    raw = os.environ.get(image_side_var(role))
    if raw and raw.strip():
        try:
            return int(raw.strip())
        except ValueError:
            raise ValueError(
                "{} is {!r}, which is not a number of pixels".format(
                    image_side_var(role), raw
                )
            )
    return IMAGE_SIDES[role]


def urls_for(role: str) -> List[str]:
    """Every server ``role`` may talk to: per-role env -> servers.yaml -> VLM_BASE_URL -> ROLES."""
    load_dotenv()
    if role not in ROLES:
        raise KeyError(
            "no such role {!r}; this project has {}".format(
                role, ", ".join(sorted(ROLES))
            )
        )
    override = os.environ.get(env_var(role)) or ""
    listed = [part.strip() for part in override.split(",") if part.strip()]
    if listed:
        return listed
    from_file = servers_file().get(role)
    if from_file:
        return from_file
    base = (
        os.environ.get("VLM_BASE_URL") or os.environ.get("QWEN_BASE_URL") or ""
    ).strip()
    if base:
        return [part.strip() for part in base.split(",") if part.strip()]
    return list(ROLES[role])


# --------------------------------------------------------- spreading a role over replicas
#
# The counter is module-level and keyed by URL, not per client, because one process builds
# several executor clients (run_sim.py gives the Proposer and the MotionSupervisor one each)
# and two clients each counting only their own calls would both see an idle server and both
# pick it. The round-robin turn starts at this process's pid so that ten sweep_missions
# SUBPROCESSES -- they are processes, not threads, so they cannot see each other's in-flight
# counts -- do not all open on the same replica.
_PICK_LOCK = threading.Lock()
_IN_FLIGHT: Dict[str, int] = {}
_TURN = itertools.count(os.getpid())


@contextlib.contextmanager
def _busy(url: str):
    with _PICK_LOCK:
        _IN_FLIGHT[url] = _IN_FLIGHT.get(url, 0) + 1
    try:
        yield
    finally:
        with _PICK_LOCK:
            _IN_FLIGHT[url] = max(0, _IN_FLIGHT.get(url, 1) - 1)


def _least_busy_first(clients: Sequence[QwenClient]) -> List[QwenClient]:
    """The order to try the replicas in: fewest calls in flight from this process, then turn."""
    with _PICK_LOCK:
        turn = next(_TURN)
    ranked = sorted(
        enumerate(clients),
        key=lambda pair: (
            _IN_FLIGHT.get(pair[1].url, 0),
            (pair[0] - turn) % len(clients),
        ),
    )
    return [client for _, client in ranked]


def _unreachable(reply: VlmReply) -> bool:
    """True when the server was never reached -- the one error worth trying a replica for."""
    return bool(
        reply is not None
        and reply.error.startswith("cannot reach the model")
        and "timed out" not in reply.error
    )


class ReplicatedClient:
    """A role served by several identical servers, used as if it were one client."""

    def __init__(self, clients: Sequence[QwenClient]):
        self.clients: List[QwenClient] = list(clients)

    def __getattr__(self, name: str):
        if name == "clients":  # before __init__, or after an unpickle
            raise AttributeError(name)
        return getattr(self.clients[0], name)

    def ask_json(self, *args, **kwargs) -> VlmReply:
        """Ask the least busy replica, and on a transport failure ask the next one -- once."""
        reply = None
        for client in _least_busy_first(self.clients):
            with _busy(client.url):
                reply = client.ask_json(*args, **kwargs)
            if not _unreachable(reply):
                break
        return reply

    def health(self):
        """Reachable if ANY replica is: one server down is capacity lost, not a dead role."""
        checked = [client.health() for client in self.clients]
        return any(ok for ok, _ in checked), "; ".join(detail for _, detail in checked)


def _named(role: str, client: QwenClient) -> QwenClient:
    """Tag the client with whose it is, so a recorded call says which role made it."""
    client.role = role
    return client


def client_for(role: str, **kwargs):
    """A client pointed at ``role``'s server(s), sending ``role``'s picture size, asking for
    ``QWEN_<ROLE>_MODEL`` (or ``VLM_MODEL``) when one is set."""
    load_dotenv()
    kwargs.setdefault("image_side", image_side_for(role))
    kwargs.setdefault("enable_thinking", thinking_for(role))
    if "timeout_s" not in kwargs and os.environ.get("VLM_TIMEOUT_S"):
        timeout = float(os.environ["VLM_TIMEOUT_S"])
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("VLM_TIMEOUT_S must be finite and positive")
        kwargs["timeout_s"] = timeout
    model = os.environ.get("QWEN_{}_MODEL".format(role.upper())) or os.environ.get(
        "VLM_MODEL"
    )
    if model:
        kwargs.setdefault("model", model)

    def _make_one(url: str) -> QwenClient:
        per = dict(kwargs)
        key = resolve_api_key(url, role=role, explicit_key=per.get("api_key"))
        per["api_key"] = key
        per["provider"] = resolve_provider(
            url, key, role=role, explicit_provider=per.get("provider")
        )
        return _named(role, QwenClient(url=url, **per))

    if "url" in kwargs:
        url = kwargs.pop("url")
        return _make_one(url)
    urls = urls_for(role)
    if len(urls) == 1:
        return _make_one(urls[0])
    return ReplicatedClient([_make_one(url) for url in urls])
