"""Client-side orchestration of a worker-owned, continuous raw episode."""

from __future__ import annotations

from concurrent.futures import Future
import threading
import time

from enactive.runtime.client.rollout_capture import ControlEventWriter


def _background(function) -> Future:
    """Bounded by the session's per-operation slots; never spawn a robot process."""
    future = Future()

    def run():
        try:
            future.set_result(function())
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=run, name="intervention-io", daemon=True).start()
    return future


class InterventionSession:
    def __init__(self, backend, client, dashboard, episode_id, directory, *, timeout_s=15.0):
        self.backend, self.client, self.dashboard = backend, client, dashboard
        self.episode_id = str(episode_id)
        self.timeout_s = float(timeout_s)
        self.writer = ControlEventWriter(directory)
        try:
            self.state = backend.begin_intervention_episode(self.episode_id)
            self.writer.append(self.state)
        except BaseException:
            self.writer.close()
            raise
        self.revision = 0
        self.pending = None
        self.context = None
        self.invalidating = None
        self.invalidate_needed = None
        self.inference = None
        self.observation = None
        self.act_calls = 0
        self.execution = None
        self.poll = None
        self.preview = None
        self.last_poll = 0.0
        self.last_preview = 0.0
        self.context_needed = False
        self.policy_ready = False
        self.budget_exhausted = False
        self.terminal_control = None
        self.terminal_error = ""
        self.closed = False
        self._control = None
        self.request("policy", reason="episode_start")

    @property
    def epoch(self):
        return int(self.state["control_epoch"])

    @property
    def finished(self):
        return self.state.get("phase") == "ENDED" or bool(self.terminal_error)

    def _show(self, phase=None, reason=""):
        self.dashboard.set_intervention_state(
            phase or self.state["phase"],
            control_epoch=self.epoch,
            reason=reason,
            budget_exhausted=self.budget_exhausted,
        )

    def _accept(self, state):
        self.writer.append(state)
        if int(state.get("control_epoch", -1)) < self.epoch or int(
            (state.get("events") or [{}])[-1].get("event_seq", -1)
        ) < int((self.state.get("events") or [{}])[-1].get("event_seq", -1)):
            return
        if int(state["control_epoch"]) > self.epoch:
            self.revision += 1
            self.policy_ready = False
        self.state = state
        if state["phase"] not in {"POLICY", "TO_POLICY"}:
            self.policy_ready = False
        self._show(reason=(state.get("events") or [{}])[-1].get("reason", ""))

    def request(self, source, *, reason="operator"):
        if self.finished:
            return
        if source == "policy" and self.budget_exhausted:
            self.dashboard.set_message("本条模型调用预算已耗尽；可人工接管或成功/失败结束")
            return
        self.revision += 1
        self.policy_ready = False
        self.context_needed = False
        future = self.backend.request_control_source(source, episode_id=self.episode_id, reason=reason)
        self.pending = (future, source, time.monotonic(), self.revision)
        self._show({"human": "TO_HUMAN", "policy": "TO_POLICY", "hold": "SAFE_HOLD", "end": "ENDING"}[source], reason)

    def _handle_control(self):
        control = self.dashboard.pop_control()
        if control is None:
            return
        if control.startswith("rollout_label:"):
            if self.terminal_control is None:
                self.terminal_control = control
                self.request("end", reason=control)
            return
        if self.terminal_control is not None:
            self.dashboard.finish_control(control)
            return
        if control.startswith("intervention:"):
            source = control.split(":", 1)[1]
            if self.pending is not None or source not in {"policy", "human", "hold"}:
                self.dashboard.finish_control(control)
                return
            self._control = control
            self.request(source)
            if self.pending is None:
                self.dashboard.finish_control(control)
            return
        self.dashboard.set_message("当前干预 episode 中不允许复位或切换任务；请先标注结束")
        self.dashboard.finish_control(control)

    def pump(self):
        self._handle_control()
        now = time.monotonic()
        if self.pending is not None:
            future, source, started, revision = self.pending
            if future.done():
                self.pending = None
                try:
                    result = future.result()
                    if result.get("cancelled"):
                        raise RuntimeError("control transition was superseded")
                    if not result.get("stopped"):
                        raise RuntimeError("worker did not confirm stopped feedback")
                    self._accept(result)
                    self.context_needed = source == "policy"
                    if source != "policy":
                        self.invalidate_needed = self.epoch
                except Exception as exc:
                    if source == "end":
                        self.terminal_error = str(exc)
                    else:
                        self.request("hold", reason=str(exc)) if source != "hold" else self._show("SAFE_HOLD", str(exc))
                    self.dashboard.set_message(str(exc))
                if self._control:
                    self.dashboard.finish_control(self._control)
                    self._control = None
            elif now - started > self.timeout_s:
                # Never open either source on an unacknowledged handover. Fence a late ack.
                self.pending = None
                if source == "end":
                    self.terminal_error = "control release acknowledgement timed out"
                elif source != "hold":
                    self.request("hold", reason="handover_timeout")
                else:
                    self._show("SAFE_HOLD", "控制停止确认超时，禁止恢复模型；请检查硬件")
                self.context_needed = False
        if self.context is not None and self.context[0].done():
            future, revision, epoch, _ = self.context
            self.context = None
            try:
                future.result()
                if (
                    revision == self.revision
                    and epoch == self.epoch
                    and self.pending is None
                    and self.state["phase"] == "TO_POLICY"
                    and not self.finished
                ):
                    self.policy_ready = True
                    self._show("TO_POLICY", "已清空策略上下文，等待新观测推理")
            except Exception as exc:
                if revision == self.revision and not self.finished:
                    self.request("hold", reason="policy_context_error")
                    self.dashboard.set_message(str(exc))
        if self.context is not None and now - self.context[3] > self.timeout_s and self.policy_ready is False:
            if self.context[1] == self.revision and self.pending is None:
                self.request("hold", reason="policy_context_timeout")
        if self.context_needed and self.context is None and self.pending is None and not self.finished:
            self.context_needed = False
            epoch = self.epoch
            self.context = (
                _background(
                    lambda epoch=epoch: self.client.policy_context(
                        episode_id=self.episode_id, control_epoch=epoch, operation="reset_for_resume"
                    )
                ),
                self.revision,
                epoch,
                now,
            )
        if self.invalidating is not None and self.invalidating.done():
            try:
                self.invalidating.result()
            except Exception as exc:
                # The physical gate is already closed or HUMAN. A newer reset
                # may legitimately supersede this invalidate; never reopen here.
                self.dashboard.set_message(f"策略旧请求取消未确认，恢复前必须重置上下文：{exc}")
            self.invalidating = None
        if self.invalidate_needed is not None and self.invalidating is None:
            epoch, self.invalidate_needed = self.invalidate_needed, None
            self.invalidating = _background(
                lambda epoch=epoch: self.client.policy_context(
                    episode_id=self.episode_id, control_epoch=epoch, operation="invalidate"
                )
            )
        if self.poll is not None and self.poll.done():
            future, self.poll = self.poll, None
            result = future.result()
            if self.pending is None and not self.finished:
                self._accept(result)
        if now - self.last_poll >= 0.1 and self.poll is None and self.pending is None and not self.finished:
            self.last_poll = now
            self.poll = self.backend.control_state()
        if self.preview is not None and self.preview.done():
            preview, self.preview = self.preview, None
            try:
                obs = preview.result()
                self.dashboard.update_raw(obs["rgb"])
            except Exception as exc:
                if not self.finished and self.pending is None:
                    self.request("hold", reason=f"preview_error: {exc}")
        if (
            self.state["phase"] in {"HUMAN", "SAFE_HOLD"}
            and now - self.last_preview >= 0.1
            and self.preview is None
            and self.pending is None
            and not self.finished
        ):
            self.last_preview = now
            self.preview = _background(self.backend.get_observation)

    def wait_policy(self):
        while not self.finished:
            self.pump()
            if self.policy_ready and self.pending is None and self.preview is None and self.dashboard.is_running():
                return True
            time.sleep(0.01)
        return False

    @property
    def observation_token(self):
        return self.revision, self.epoch

    def _policy_current(self, token):
        return (
            not self.finished
            and token == self.observation_token
            and self.policy_ready
            and self.pending is None
            and self.state["phase"] in {"POLICY", "TO_POLICY"}
        )

    def observe(self):
        token = self.observation_token
        started = time.monotonic()
        while self.observation is not None and not self.observation.done():
            self.pump()
            if not self._policy_current(token):
                return None
            if time.monotonic() - started > self.timeout_s:
                raise TimeoutError("previous observation acknowledgement timed out")
            time.sleep(0.01)
        self.observation = _background(self.backend.get_observation)
        while not self.observation.done():
            self.pump()
            if not self._policy_current(token):
                return None
            if time.monotonic() - started > self.timeout_s:
                self.request("hold", reason="observation_timeout")
                return None
            time.sleep(0.01)
        self.pump()
        if not self._policy_current(token):
            return None
        return self.observation.result(), token

    def infer(self, observation, *, token=None):
        # The caller snapshots this token BEFORE reading sensors. Never send an
        # observation acquired on the other side of a handover, even if /act was idle.
        token = self.observation_token if token is None else token
        self.pump()
        if not self._policy_current(token):
            return None
        _, epoch = token
        while self.inference is not None and not self.inference.done():
            self.pump()
            if not self._policy_current(token):
                return None
            time.sleep(0.01)
        self.act_calls += 1
        self.inference = _background(lambda: self.client.act({**observation, "control_epoch": epoch}))
        while not self.inference.done():
            self.pump()
            if not self._policy_current(token):
                return None
            time.sleep(0.01)
        self.pump()
        if not self._policy_current(token):
            return None
        result = self.inference.result()
        if result.get("control_epoch") != epoch:
            raise RuntimeError("policy response has a stale or missing control_epoch")
        return result

    def execute(self, result):
        token = self.observation_token
        self.pump()
        if not self._policy_current(token) or result.get("control_epoch") != self.epoch:
            return False
        if self.execution is not None and not self.execution.done():
            raise RuntimeError("previous action execution has not stopped")
        self.execution = _background(lambda: self.backend.apply_actions(result))
        started = time.monotonic()
        while not self.execution.done():
            self.pump()
            if time.monotonic() - started > self.timeout_s:
                self.request("end", reason="execution_ack_timeout")
                self.terminal_error = "action execution acknowledgement timed out"
                return False
            time.sleep(0.01)
        if not self._policy_current(token):
            return False
        executed = self.execution.result()
        if executed is False:
            return False
        # Do not wait for a periodic poll to display POLICY after the first chunk.
        self.poll = self.backend.control_state()
        self.pump()
        return self._policy_current(token)

    def wait_terminal(self, *, budget=False, reason="model_stop"):
        if budget:
            self.budget_exhausted = True
        human_owned = self.state["phase"] == "HUMAN" or (self.pending is not None and self.pending[1] == "human")
        if not self.finished and self.terminal_control is None and not (budget and human_owned):
            self.request("hold", reason="max_calls" if budget else reason)
        self._show(reason="模型调用预算已耗尽，可人工纠正或标注结束" if budget else reason)
        while not self.finished:
            self.pump()
            time.sleep(0.01)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.state.get("phase") != "ENDED":
                result = self.backend.request_control_source(
                    "end", episode_id=self.episode_id, reason="client_close"
                ).result(timeout=self.timeout_s)
                if not result.get("stopped") or result.get("phase") != "ENDED":
                    raise RuntimeError("worker did not acknowledge final control release")
                self.writer.append(result)
                self.state = result
            self._show()
            # A scoped cancellation is bounded and cannot give control back to
            # an old episode; the server retains closed-episode tombstones.
            for future in (self.context[0] if self.context else None, self.invalidating):
                if future is not None:
                    future.result(timeout=self.timeout_s)
        finally:
            self.writer.close()
