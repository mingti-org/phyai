"""Cache publication and recovery for both native Iluvatar loaders."""

from __future__ import annotations

import ctypes
import fcntl
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from phyai_kernel.iluvatar import _library, attention


def test_capture_info_runtime_in_corex_lib(monkeypatch, tmp_path):
    monkeypatch.setattr(attention, "_cudart", None)
    monkeypatch.setenv("COREX_PATH", str(tmp_path))
    runtime = Mock()
    paths = []

    def load(path):
        paths.append(path)
        if path == str(tmp_path / "lib" / "libcudart.so"):
            return runtime
        raise OSError(path)

    monkeypatch.setattr(ctypes, "CDLL", load)
    assert attention._load_cudart() is runtime
    assert paths == [str(tmp_path / p / "libcudart.so") for p in ("lib64", "lib")]
    monkeypatch.setattr(attention, "_cudart", None)
    monkeypatch.setenv("COREX_PATH", str(tmp_path / "missing"))
    assert attention._capture_graph_info(None) == (0, 0, -1)


@pytest.fixture(params=["kernels", "fmha"])
def loader(request, monkeypatch, tmp_path):
    if request.param == "kernels":
        module, load, name = _library, _library.load, "_iluvatar_test.so"
        compiler = "_compile"
    else:
        module, load, name = attention, attention._load, "_fmha_test.so"
        compiler = "_compile_fmha"

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    primary = _library.jit_cache_dir() / name
    assert primary.is_relative_to(tmp_path)
    monkeypatch.setattr(module, "_lib", None)
    monkeypatch.setattr(module, "source_fingerprint", lambda *_: "test")
    builds = []

    def build(source, output, **kwargs):
        builds.append(output)
        output.write_bytes(b"valid")

    def cdll(filename):
        path = Path(filename)
        data = path.read_bytes()
        if data == b"corrupt":
            raise OSError("invalid ELF header")
        if data == b"incomplete":
            return object()  # The real binder must reject missing exports.
        assert data == b"valid"
        return Mock(_name=filename)

    monkeypatch.setattr(module, compiler, build)
    monkeypatch.setattr(ctypes, "CDLL", cdll)
    return module, load, primary, builds


def test_readonly_hit_needs_no_writable_cache(loader, monkeypatch):
    _, load, primary, builds = loader
    primary.write_bytes(b"valid")
    primary.chmod(0o444)
    monkeypatch.setattr(
        _library, "jit_cache_dir", lambda: pytest.fail("probed writable cache")
    )

    assert load()._name == str(primary)
    assert not builds
    assert list(primary.parent.iterdir()) == [primary]


@pytest.mark.parametrize("bad", [b"corrupt", b"incomplete"])
@pytest.mark.parametrize("readonly", [True, False])
def test_bad_prebuilt_reuses_separate_rebuild(
    loader, monkeypatch, tmp_path, bad, readonly
):
    module, load, primary, builds = loader
    primary.write_bytes(bad)
    primary.chmod(0o444)
    cache = primary.parent
    if readonly:
        cache = tmp_path / "fallback"
        cache.mkdir(mode=0o700)
        monkeypatch.setattr(_library, "_fallback_cache_dir", cache)
        monkeypatch.setattr(_library, "_is_writable_dir", lambda path: path == cache)

    lib = load()
    assert load() is lib
    assert builds == [Path(lib._name)]
    assert primary.read_bytes() == bad
    (rebuilt,) = [p for p in cache.glob("*.so") if p != primary]
    assert rebuilt.name != primary.name
    assert rebuilt.read_bytes() == b"valid"

    # A fresh loader must find the on-disk recovery without another compile.
    module._lib = None
    assert load()._name == str(rebuilt)
    assert len(builds) == 1


@pytest.mark.parametrize("stage", ["load", "bind", "replace"])
def test_failed_publication_cleans_up_and_retry_uses_fresh_path(
    loader, monkeypatch, stage
):
    module, load, primary, builds = loader
    bind_name = "_bind" if module is _library else "_bind_fmha"
    error = AttributeError if stage == "bind" else OSError

    def fail(*_):
        assert not primary.exists()
        with primary.with_suffix(".so.lock").open() as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise error(f"{stage} failed")

    with monkeypatch.context() as patch:
        if stage == "load":
            patch.setattr(ctypes, "CDLL", fail)
        elif stage == "bind":
            patch.setattr(module, bind_name, fail)
        else:
            patch.setattr(os, "replace", fail)
        with pytest.raises(error, match=f"{stage} failed"):
            load()

    assert module._lib is None
    assert not primary.exists()
    assert not builds[0].exists()
    lib = load()
    assert builds[0] != builds[1] == Path(lib._name)
    assert primary.read_bytes() == b"valid"
    assert not builds[1].exists()
