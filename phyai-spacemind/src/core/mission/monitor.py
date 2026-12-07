"""Thread-safe background SceneMonitor signaling via InvalidationToken (L4c, fixes P1-1)."""

from __future__ import annotations

import threading
from typing import Any, Callable, Mapping, Optional

from pydantic import ValidationError

from src.contracts.deliberation import Alert, Subgoal
from src.contracts.evidence import EvidenceLog
from src.contracts.observation import Observation
from src.core.execution.telemetry import TelemetryRenderer, assert_clean_prompt_text
from src.vlm.endpoints import image_label_kwargs


class InvalidationToken:
    """Thread-safe pair of events signaling stop or anchor re-localization to SubgoalRunner."""

    def __init__(self) -> None:
        self.stop_event = threading.Event()
        self.invalidate_anchor_event = threading.Event()

    def request_stop(self) -> None:
        self.stop_event.set()

    def request_reanchor(self) -> None:
        self.invalidate_anchor_event.set()

    def reset(self) -> None:
        self.stop_event.clear()
        self.invalidate_anchor_event.clear()


class SceneMonitor:
    """Read-only background safety monitor (zero cross-thread mutation of runner internal state)."""

    def __init__(
        self,
        vlm_client: Any,
        planner_prompts: Mapping[str, Any],
        renderer: TelemetryRenderer,
        evidence: EvidenceLog,
        *,
        poll_interval_s: float = 3.0,
    ) -> None:
        self.client = vlm_client
        self.prompts = dict(planner_prompts)
        self.renderer = renderer
        self.evidence = evidence
        self.poll_interval_s = max(0.5, float(poll_interval_s))
        self._shutdown = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def check_once(
        self, subgoal: Subgoal, obs: Observation, token: InvalidationToken
    ) -> Optional[Alert]:
        cfg = self.prompts.get("monitor") or {}
        system = str(cfg.get("system") or "")
        tmpl = str(cfg.get("text") or "{subgoal}\n{criterion}\n{robot}")
        prompt = tmpl.format(
            subgoal=subgoal.subgoal,
            criterion=subgoal.criterion,
            robot=self.renderer.render_telemetry(obs.telemetry),
        )
        assert_clean_prompt_text(system)
        assert_clean_prompt_text(prompt)
        reply = self.client.ask_json(
            prompt,
            images=list(obs.images),
            system=system,
            **image_label_kwargs(self.client, obs.camera_names),
        )
        if not reply.ok or not isinstance(reply.data, dict):
            return None
        try:
            alert = Alert.model_validate(reply.data)
        except ValidationError:
            return None
        if alert.level in ("attention", "stop"):
            self.evidence.record(
                "alert",
                subgoal.name,
                f"monitor {alert.level} ({alert.finding}): {alert.because}",
                {"level": alert.level, "finding": alert.finding},
            )
        if alert.finding in ("scene_changed", "wrong_object", "dropped"):
            token.request_reanchor()
        if alert.level == "stop":
            token.request_stop()
        return alert

    def start(
        self,
        subgoal: Subgoal,
        observe: Callable[[], Optional[Observation]],
        token: InvalidationToken,
    ) -> None:
        self.stop()
        self._shutdown.clear()
        # Consume cached read-only snapshots published by the control loop (never issue concurrent hardware I/O).
        reader: Callable[[], Optional[Observation]] = getattr(
            observe, "latest", observe
        )

        def _worker() -> None:
            last_key: Optional[tuple[float, int]] = None
            while not self._shutdown.wait(self.poll_interval_s):
                obs = reader()
                if obs is None:
                    continue
                key = (
                    round(float(obs.telemetry.sim_time_s), 3),
                    int(obs.telemetry.frame_epoch),
                )
                if key == last_key:
                    # Skip duplicate checks on an unchanged snapshot (e.g. during a blocking closed-loop skill)
                    continue
                last_key = key
                self.check_once(subgoal, obs, token)

        self._thread = threading.Thread(
            target=_worker, name=f"scene-monitor-{subgoal.name}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._shutdown.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
