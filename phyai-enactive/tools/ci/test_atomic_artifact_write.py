from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from threading import Barrier, Lock

import pytest

from enactive.core.checkpoint.publication import write_checkpoint_json
from enactive.core.common.json_utils import atomic_write_text


@pytest.mark.parametrize("checkpoint", [False, True], ids=["text", "checkpoint"])
def test_concurrent_artifact_writers_each_publish_a_complete_payload(tmp_path, monkeypatch, checkpoint):
    destination = tmp_path / "result.json"
    payloads = ("first", "第二")
    published = []
    ready_to_publish = Barrier(len(payloads), timeout=10)
    publish_lock = Lock()
    replace = os.replace

    def observe_publish(source, target):
        if Path(target) != destination:
            return replace(source, target)
        ready_to_publish.wait()
        with publish_lock:
            replace(source, target)
            published.append(json.loads(destination.read_text(encoding="utf-8"))["episode"])

    def publish(episode):
        payload = {"episode": episode}
        if checkpoint:
            write_checkpoint_json(destination, payload)
        else:
            atomic_write_text(destination, json.dumps(payload, ensure_ascii=False) + "\n")

    monkeypatch.setattr(os, "replace", observe_publish)
    with ThreadPoolExecutor(max_workers=len(payloads)) as writers:
        list(writers.map(publish, payloads))

    assert sorted(published) == sorted(payloads)
    assert list(tmp_path.iterdir()) == [destination]


def test_artifact_encoding_failure_preserves_published_result(tmp_path):
    destination = tmp_path / "result.json"
    original = '{"episode": "committed"}\n'
    atomic_write_text(destination, original)

    with pytest.raises(UnicodeEncodeError):
        atomic_write_text(destination, '{"episode": "第二"}\n', encoding="ascii")

    assert destination.read_text(encoding="utf-8") == original
    assert list(tmp_path.iterdir()) == [destination]
