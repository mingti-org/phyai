"""Multimodal JSON VLM client supporting SGLang, Bailian, and OpenAI (L3, zero global RECORDER)."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image

from src.contracts.recording import RecorderSink

DEFAULT_URL = "http://127.0.0.1:8081/v1"
DEFAULT_MODEL = "qwen"
KEY_FILE_VAR = "VLM_API_KEY_FILE"
REASONING_TOKENS = int(os.environ.get("VLM_REASONING_TOKENS", "4000"))
REASONING_EFFORT = os.environ.get("VLM_REASONING_EFFORT", "low")
MIN_OUTPUT_TOKENS = 1500
DEFAULT_ENABLE_THINKING = True
DEFAULT_TEMPERATURE = float(os.environ.get("QWEN_TEMPERATURE", "0"))
MAX_TRIES = 3
RETRY_BACKOFF_S = (2.0, 4.0, 8.0)

_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
_BAILIAN_HOST_FRAGMENTS = ("dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com")
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def _reasoning_tokens() -> int:
    raw = os.environ.get("VLM_REASONING_TOKENS")
    return max(1, int(raw.strip())) if raw and raw.strip() else REASONING_TOKENS


def _reasoning_effort() -> str:
    raw = os.environ.get("VLM_REASONING_EFFORT")
    return raw.strip() if raw and raw.strip() else REASONING_EFFORT


def _is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").strip().lower()
    return (not host) or (host in _LOCAL_HOSTS) or host.endswith(".local")


def _is_bailian_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").strip().lower()
    return any(frag in host for frag in _BAILIAN_HOST_FRAGMENTS)


def normalize_provider(raw: Optional[str]) -> str:
    token = (raw or "").strip().lower()
    if not token:
        return ""
    if token in ("bailian", "dashscope", "aliyun", "qwen_api"):
        return "bailian"
    if token in ("sglang", "local", "vllm"):
        return "sglang"
    if token in ("openai", "hosted"):
        return "openai"
    raise ValueError(
        f"unsupported VLM provider {raw!r} (use sglang, bailian, or openai)"
    )


def resolve_api_key(
    url: str, role: str = "", explicit_key: Optional[str] = None
) -> str:
    if explicit_key is not None:
        return explicit_key.strip()
    if role:
        role_key = os.environ.get(f"QWEN_{role.upper()}_API_KEY", "").strip()
        if role_key:
            return role_key
    vlm_key = os.environ.get("VLM_API_KEY", "").strip()
    if vlm_key:
        return vlm_key
    if not _is_local_url(url):
        ds_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if ds_key:
            return ds_key
    key_file = os.environ.get(KEY_FILE_VAR, "").strip()
    if key_file:
        with open(key_file, encoding="utf-8") as handle:
            return handle.read().strip()
    return ""


def resolve_provider(
    url: str, api_key: str, role: str = "", explicit_provider: Optional[str] = None
) -> str:
    if explicit_provider:
        return normalize_provider(explicit_provider)
    if role:
        role_prov = os.environ.get(f"QWEN_{role.upper()}_PROVIDER", "").strip()
        if role_prov:
            return normalize_provider(role_prov)
    env_prov = os.environ.get("VLM_PROVIDER", "").strip()
    if env_prov:
        return normalize_provider(env_prov)
    if _is_bailian_url(url):
        return "bailian"
    if api_key and not _is_local_url(url):
        return "openai"
    return "sglang"


def parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    token = raw.strip().lower()
    if token in _TRUE_STRINGS:
        return True
    if token in _FALSE_STRINGS:
        return False
    raise ValueError(f"{name}={raw!r} is not a boolean")


@dataclass
class VlmReply:
    data: Optional[Dict[str, Any]]
    text: str = ""
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    salvaged_from: str = ""
    error: str = ""
    finish_reason: str = ""
    recording_call_id: Optional[int] = None
    routing: Optional[Dict[str, Any]] = None

    @property
    def ok(self) -> bool:
        return self.data is not None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "data": self.data,
            "latency_s": round(self.latency_s, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "salvaged_from": self.salvaged_from,
            "error": self.error,
            "finish_reason": self.finish_reason,
            "text": self.text[:400],
            "recording_call_id": self.recording_call_id,
        }


def encode_image_bytes(rgb: np.ndarray, side: int = 512, quality: int = 90) -> bytes:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if side and max(image.size) > side:
        scale = side / float(max(image.size))
        image = image.resize(
            (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
            Image.LANCZOS,
        )
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _worth_retrying(exc: Optional[BaseException], status: Optional[int]) -> str:
    if exc is not None:
        return f"{type(exc).__name__}: {exc}"
    if status == 429:
        return "HTTP 429 (rate limited)"
    if status is not None and status >= 500:
        return f"HTTP {status}"
    return ""


def _parse_stream_response(response: Any) -> Tuple[str, str, str, Dict[str, Any]]:
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    finish_reason = ""
    usage: Dict[str, Any] = {}
    for raw_line in response.iter_lines(decode_unicode=True):
        if not raw_line:
            continue
        line = (
            raw_line.decode("utf-8", errors="replace")
            if isinstance(raw_line, bytes)
            else str(raw_line)
        ).strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if not data_str or data_str == "[DONE]":
            if data_str == "[DONE]":
                break
            continue
        try:
            chunk = json.loads(data_str)
        except ValueError:
            continue
        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
            usage = chunk["usage"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        first = choices[0] or {}
        if first.get("finish_reason"):
            finish_reason = str(first["finish_reason"])
        delta = first.get("delta") or {}
        if delta.get("content"):
            content_parts.append(str(delta["content"]))
        if delta.get("reasoning_content"):
            reasoning_parts.append(str(delta["reasoning_content"]))
    return "".join(content_parts), "".join(reasoning_parts), finish_reason, usage


def parse_json_reply(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    cleaned = _THINK_BLOCK.sub("", text or "").strip()
    if not cleaned:
        return None, ""
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, ""
    except ValueError:
        pass
    fenced = _FENCE.search(cleaned)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            if isinstance(parsed, dict):
                return parsed, "fenced"
        except ValueError:
            pass
    start = cleaned.find("{")
    while start >= 0:
        depth = 0
        for idx in range(start, len(cleaned)):
            if cleaned[idx] == "{":
                depth += 1
            elif cleaned[idx] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(cleaned[start : idx + 1])
                        if isinstance(parsed, dict):
                            return parsed, "embedded"
                    except ValueError:
                        break
        start = cleaned.find("{", start + 1)
    return None, ""


class QwenClient:
    """Thread-safe multimodal JSON client with explicit per-instance RecorderSink injection."""

    concurrent = True

    def __init__(
        self,
        url: str = DEFAULT_URL,
        model: str = DEFAULT_MODEL,
        timeout_s: Optional[float] = None,
        image_side: int = 512,
        temperature: Optional[float] = None,
        enable_thinking: Optional[bool] = None,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        max_tries: int = MAX_TRIES,
        backoff_s: Sequence[float] = RETRY_BACKOFF_S,
        post: Optional[Callable[..., Any]] = None,
        sleep: Optional[Callable[[float], None]] = None,
        recorder: Optional[RecorderSink | Callable[..., Any]] = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        resolved_key = resolve_api_key(self.url, explicit_key=api_key)
        self._headers = (
            {"Authorization": f"Bearer {resolved_key}"} if resolved_key else {}
        )
        self.provider = resolve_provider(
            self.url, resolved_key, explicit_provider=provider
        )
        self.enable_thinking = (
            parse_bool_env("QWEN_ENABLE_THINKING", DEFAULT_ENABLE_THINKING)
            if enable_thinking is None
            else bool(enable_thinking)
        )
        self.timeout_s = (
            float(timeout_s)
            if timeout_s is not None
            else (180.0 if self._headers else 60.0)
        )
        self.image_side = int(image_side)
        self._explicit_temperature = (temperature is not None) or bool(
            os.environ.get("QWEN_TEMPERATURE")
        )
        if temperature is not None:
            self.temperature = float(temperature)
        elif os.environ.get("QWEN_TEMPERATURE"):
            self.temperature = float(os.environ["QWEN_TEMPERATURE"])
        else:
            self.temperature = 0.6 if self.enable_thinking else DEFAULT_TEMPERATURE
        self.max_tries = max(1, int(max_tries))
        self.backoff_s = tuple(float(s) for s in backoff_s)
        self._post = post or (lambda target, **kw: requests.post(target, **kw))
        self._sleep = sleep or time.sleep
        self.recorder = recorder
        self.role = ""
        self.calls = 0
        self.failures = 0
        self.retries = 0

    def health(self) -> Tuple[bool, str]:
        try:
            reply = requests.get(
                f"{self.url}/models", headers=self._headers, timeout=10
            )
            if reply.status_code == 200:
                names = [m.get("id") for m in reply.json().get("data", [])]
                if self.model in names:
                    return True, f"{self.url} serving {self.model}"
                if self.provider == "sglang":
                    return (
                        False,
                        f"{self.url} does not serve {self.model!r}; it has {names}",
                    )
            elif self.provider == "sglang":
                reply.raise_for_status()
        except requests.RequestException as exc:
            if self.provider == "sglang":
                return False, f"cannot reach {self.url}: {exc}"
        probe_payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": "ping"}],
        }
        if self.provider == "bailian":
            probe_payload.update(max_tokens=1, enable_thinking=False)
        else:
            probe_payload.update(max_completion_tokens=1)
        try:
            probe = self._post(
                f"{self.url}/chat/completions",
                json=probe_payload,
                headers=self._headers,
                timeout=20,
            )
            if probe.status_code == 200:
                return True, f"{self.url} ({self.provider}) serving {self.model}"
            return (
                False,
                f"{self.url} ({self.provider}) probe failed HTTP {probe.status_code}: {probe.text[:200]}",
            )
        except requests.RequestException as exc:
            return False, f"cannot reach {self.url}: {exc}"

    def _build_payload(
        self,
        prompt: str,
        blobs: Sequence[bytes],
        system: Optional[str],
        max_tokens: int,
        temperature: Optional[float],
        enable_thinking: Optional[bool],
        image_labels: Optional[Sequence[str]] = None,
    ) -> Tuple[Dict[str, Any], bool]:
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for idx, blob in enumerate(blobs):
            if image_labels and idx < len(image_labels) and image_labels[idx]:
                content.append(
                    {"type": "text", "text": f"[Image {idx + 1}: {image_labels[idx]}]"}
                )
            b64 = base64.b64encode(blob).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": content}
        ]
        payload: Dict[str, Any] = {"model": self.model, "messages": messages}
        use_thinking = (
            self.enable_thinking if enable_thinking is None else bool(enable_thinking)
        )
        if temperature is not None:
            temp = temperature
        elif enable_thinking is not None and not self._explicit_temperature:
            temp = 0.6 if use_thinking else DEFAULT_TEMPERATURE
        else:
            temp = self.temperature

        if self.provider == "openai":
            payload.update(
                response_format={"type": "json_object"},
                max_completion_tokens=max(MIN_OUTPUT_TOKENS, int(max_tokens))
                + _reasoning_tokens(),
                reasoning_effort=_reasoning_effort(),
            )
        elif self.provider == "bailian":
            payload.update(
                max_tokens=max(MIN_OUTPUT_TOKENS, int(max_tokens)),
                temperature=temp,
                enable_thinking=use_thinking,
            )
            if use_thinking:
                payload.update(
                    thinking_budget=_reasoning_tokens(),
                    stream=True,
                    stream_options={"include_usage": True},
                )
                if temp > 0:
                    payload["top_p"] = 0.95
                if parse_bool_env("VLM_BAILIAN_JSON_MODE", False):
                    payload["response_format"] = {"type": "json_object"}
            else:
                default_json = (
                    not str(self.model or "").strip().lower().startswith("qwen4")
                )
                if parse_bool_env("VLM_BAILIAN_JSON_MODE", default_json):
                    payload["response_format"] = {"type": "json_object"}
        else:
            budget = max(MIN_OUTPUT_TOKENS, int(max_tokens)) + (
                _reasoning_tokens() if use_thinking else 0
            )
            payload.update(
                response_format={"type": "json_object"},
                max_tokens=budget,
                temperature=temp,
                chat_template_kwargs={"enable_thinking": use_thinking},
            )
            if use_thinking and temp > 0:
                payload["top_p"] = 0.95
        return payload, use_thinking

    def _post_with_retries(self, payload: Dict[str, Any]) -> Tuple[Optional[Any], str]:
        last_error = "the request was never sent"
        post_kwargs: Dict[str, Any] = {
            "json": payload,
            "headers": self._headers,
            "timeout": self.timeout_s,
        }
        if payload.get("stream"):
            post_kwargs["stream"] = True
        response = None
        for attempt in range(self.max_tries):
            response, exc, status = None, None, None
            try:
                response = self._post(f"{self.url}/chat/completions", **post_kwargs)
                status = response.status_code
            except requests.RequestException as problem:
                exc = problem
            why = _worth_retrying(exc, status)
            if not why:
                return response, ""
            last_error = why
            if attempt + 1 >= self.max_tries:
                break
            wait = (
                self.backoff_s[min(attempt, len(self.backoff_s) - 1)]
                if self.backoff_s
                else 0.0
            )
            if status == 429 and response is not None:
                retry_after = (getattr(response, "headers", None) or {}).get(
                    "Retry-After"
                )
                if retry_after:
                    try:
                        wait = min(60.0, max(1.0, float(retry_after)))
                    except ValueError:
                        wait = max(wait, 2.0 * (attempt + 1))
            if response is not None and hasattr(response, "close"):
                response.close()
            self.retries += 1
            print(
                f"qwen retry {attempt + 1}/{self.max_tries - 1} to {self.url} after {why} -- waiting {wait:.0f} s",
                file=sys.stderr,
                flush=True,
            )
            self._sleep(wait)
        if response is not None:
            return response, ""
        return None, f"{last_error} (gave up after {self.max_tries} tries)"

    def ask_json(
        self,
        prompt: str,
        images: Sequence[np.ndarray] = (),
        system: Optional[str] = None,
        max_tokens: int = MIN_OUTPUT_TOKENS,
        temperature: Optional[float] = None,
        routing: Optional[Dict[str, Any]] = None,
        enable_thinking: Optional[bool] = None,
        image_labels: Optional[Sequence[str]] = None,
    ) -> VlmReply:
        sources = [getattr(im, "recording_source", None) for im in images]
        blobs = [encode_image_bytes(im, self.image_side) for im in images]
        payload, _ = self._build_payload(
            prompt,
            blobs,
            system,
            max_tokens,
            temperature,
            enable_thinking,
            image_labels=image_labels,
        )
        request_started = time.time()
        started = time.monotonic()
        self.calls += 1
        response, transport = self._post_with_retries(payload)
        latency = time.monotonic() - started
        routing_copy = dict(routing) if routing is not None else None
        if response is None:
            self.failures += 1
            return self._record(
                VlmReply(
                    data=None,
                    latency_s=latency,
                    routing=routing_copy,
                    error=f"cannot reach the model: {transport}",
                ),
                prompt,
                system,
                blobs,
                sources,
                request_started,
            )
        try:
            if response.status_code != 200:
                self.failures += 1
                return self._record(
                    VlmReply(
                        data=None,
                        latency_s=latency,
                        routing=routing_copy,
                        error=f"HTTP {response.status_code}: {response.text[:300]}",
                    ),
                    prompt,
                    system,
                    blobs,
                    sources,
                    request_started,
                )
            if payload.get("stream"):
                text, reasoning_text, finish_reason, usage = _parse_stream_response(
                    response
                )
                latency = time.monotonic() - started
            else:
                body = response.json()
                first = (body.get("choices") or [{}])[0]
                choice = first.get("message", {})
                usage = body.get("usage") or {}
                text = choice.get("content") or ""
                reasoning_text = choice.get("reasoning_content") or ""
                finish_reason = str(first.get("finish_reason") or "")
        except (requests.RequestException, ValueError) as problem:
            self.failures += 1
            return self._record(
                VlmReply(
                    data=None,
                    latency_s=time.monotonic() - started,
                    routing=routing_copy,
                    error=f"failed reading model reply: {type(problem).__name__}: {problem}",
                ),
                prompt,
                system,
                blobs,
                sources,
                request_started,
            )
        finally:
            if hasattr(response, "close"):
                response.close()

        source = ""
        if not text.strip():
            text = reasoning_text
            source = "reasoning_content" if text.strip() else ""
        data, how = parse_json_reply(text)
        if data is None:
            self.failures += 1
        reply = VlmReply(
            data=data,
            text=text,
            latency_s=latency,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            reasoning_tokens=int(
                usage.get("reasoning_tokens")
                or (usage.get("completion_tokens_details") or {}).get(
                    "reasoning_tokens"
                )
                or 0
            ),
            salvaged_from=source or how,
            finish_reason=finish_reason,
            error="" if data is not None else "no JSON object in the reply",
            routing=routing_copy,
        )
        return self._record(reply, prompt, system, blobs, sources, request_started)

    def _record(
        self,
        reply: VlmReply,
        prompt: str,
        system: Optional[str],
        blobs: Sequence[bytes],
        sources: Sequence[Any],
        request_started: float,
    ) -> VlmReply:
        if self.recorder is None:
            return reply
        fn = (
            self.recorder.on_call
            if hasattr(self.recorder, "on_call")
            else self.recorder
        )
        try:
            reply.recording_call_id = fn(
                self.role,
                self.url,
                prompt,
                system,
                blobs,
                reply,
                reply.latency_s,
                image_sources=sources,
                request_started=request_started,
            )
            if isinstance(reply.routing, dict):
                reply.routing["call_id"] = reply.recording_call_id
        except (OSError, TypeError, ValueError) as exc:
            print(
                f"recording a {self.role or '?'} call failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
        return reply
