"""The local worker protocol survives pipe fragmentation and isolated SDK Python."""

from io import BytesIO
from pathlib import Path
import pickle
import struct
import subprocess
import sys

import pytest

from enactive.core.common.framed_pickle import read_framed_pickle, write_framed_pickle


class FragmentedPipe(BytesIO):
    def read(self, size=-1):
        return super().read(min(size, 3))

    def write(self, data):
        return super().write(data[:2])


def test_partial_reads_and_writes_preserve_consecutive_frames():
    stream = FragmentedPipe()
    values = [{"command": "step", "joint_targets": [[0.1, 0.2]]}, {"ok": True, "data": b"x" * 100}]
    for value in values:
        write_framed_pickle(stream, value)
    stream.seek(0)
    assert [read_framed_pickle(stream) for _ in values] == values


@pytest.mark.parametrize("payload,error", [(b"", "closed"), (b"123", "closed"), (struct.pack(">Q", 10) + b"12", "truncated")])
def test_eof_reports_frame_boundary(payload, error):
    with pytest.raises(EOFError, match=error):
        read_framed_pickle(FragmentedPipe(payload))


def test_corrupt_pickle_is_not_converted_to_worker_success():
    with pytest.raises(pickle.UnpicklingError):
        read_framed_pickle(BytesIO(struct.pack(">Q", 3) + b"bad"))


def test_protocol_import_and_roundtrip_without_site_packages():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-S", "-c", (
            "from io import BytesIO; "
            "from enactive.core.common.framed_pickle import read_framed_pickle, write_framed_pickle; "
            "stream=BytesIO(); write_framed_pickle(stream, {'ok':True}); stream.seek(0); "
            "assert read_framed_pickle(stream) == {'ok':True}"
        )], cwd=root, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("worker", ["evtbench_worker.py", "agx_cobot/worker.py"])
def test_native_worker_script_loads_protocol_without_site_packages(tmp_path, worker):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-S", "-c", (
            "import runpy, sys; "
            "worker=runpy.run_path(sys.argv[1], run_name='protocol_import_test'); "
            "assert callable(worker['read_framed_pickle']); "
            "assert 'numpy' not in sys.modules and 'torch' not in sys.modules"
        ), str(root / "enactive/runtime/simulator" / worker)],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
