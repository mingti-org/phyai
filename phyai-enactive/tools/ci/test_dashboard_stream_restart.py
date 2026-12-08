"""Dashboard reconnects must not wait for a previous process's frame count."""
import json
import struct

from enactive.runtime.client.dashboard import Dashboard


def header(payload):
    assert payload is not None
    size = struct.unpack("<I", payload[:4])[0]
    return json.loads(payload[4:4 + size])


def publish(dashboard, value=b"frame"):
    with dashboard._cond:
        dashboard._publish_frame_bundle_locked("raw", {"front": value})


def test_restarted_dashboard_serves_frame_to_previous_session_cursor():
    previous = Dashboard(autostart=False)
    publish(previous)
    old = header(previous.wait_for_frame_bundle(timeout=0))
    restarted = Dashboard(autostart=False)
    publish(restarted, b"new-frame")
    new = header(restarted.wait_for_frame_bundle(
        after=3730, stream_id=old["stream_id"], timeout=0,
    ))
    assert new["sequence"] == 1
    assert new["stream_id"] != old["stream_id"]
    assert new["stream_id"] == restarted._state["frame_stream_id"]


def test_same_session_waits_for_a_new_frame():
    dashboard = Dashboard(autostart=False)
    publish(dashboard)
    first = header(dashboard.wait_for_frame_bundle(timeout=0))
    assert dashboard.wait_for_frame_bundle(
        after=1, stream_id=first["stream_id"], timeout=0,
    ) is None
    publish(dashboard)
    next_frame = header(dashboard.wait_for_frame_bundle(
        after=1, stream_id=first["stream_id"], timeout=0,
    ))
    assert next_frame["sequence"] == 2
    assert next_frame["stream_id"] == first["stream_id"]


def test_new_session_without_images_does_not_return_an_empty_bundle():
    dashboard = Dashboard(autostart=False)
    assert dashboard.wait_for_frame_bundle(
        after=3730, stream_id="previous-server", timeout=0,
    ) is None
