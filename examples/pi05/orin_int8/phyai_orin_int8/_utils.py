from pathlib import Path
import hashlib, importlib.util, json, sys


def source_module(name, path):
    path = Path(path).resolve()
    qualified = "phyai_orin_int8._loaded_" + name
    old = sys.modules.get(qualified)
    if old is not None:
        if Path(old.__file__).resolve() != path:
            raise ImportError("module source collision: " + qualified)
        return old
    spec = importlib.util.spec_from_file_location(qualified, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(qualified, None)
        raise
    return mod


def digest(t):
    return hashlib.sha256(
        t.detach()
        .cpu()
        .contiguous()
        .reshape(-1)
        .view(__import__("torch").uint8)
        .numpy()
        .tobytes()
    ).hexdigest()


def write_json(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
