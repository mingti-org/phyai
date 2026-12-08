"""Verify the reviewed pi05_base source and converted checkpoint identity.

Both Stage1 CI recipes use this admission boundary. The reviewed receipt digest
attests source authenticity; local input and conversion bytes are rehashed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_pretrained_provenance(
    checkpoint: Path, receipt: Path | None, expected: str | None, checkpoint_sha256: str
) -> dict:
    if receipt is None or not expected or file_sha256(receipt) != expected:
        raise ValueError("Upstream Stage1 requires a provenance receipt with its reviewed SHA256")
    value = json.loads(receipt.read_text())
    if (
        value.get("schema") != "enactive.pi05-base-provenance.v1"
        or value.get("source_family") != "pi05_base"
        or value.get("source_base_uri") != "gs://openpi-assets/checkpoints/pi05_base"
        or value.get("converted_checkpoint_sha256") != checkpoint_sha256
    ):
        raise ValueError("Pretrained provenance does not identify the reviewed pi05_base conversion")
    checked = {}
    for name in ("source_base_manifest", "conversion_input", "conversion_receipt"):
        identity = value[name]
        path = Path(identity["path"])
        if not path.is_absolute() or file_sha256(path) != identity["sha256"]:
            raise ValueError(f"Pretrained provenance bytes changed: {name}")
        checked[name] = identity
    conversion = json.loads(Path(checked["conversion_receipt"]["path"]).read_text())
    bindings = {
        "source_base_manifest_sha256": checked["source_base_manifest"]["sha256"],
        "conversion_input_sha256": checked["conversion_input"]["sha256"],
        "converted_checkpoint_sha256": checkpoint_sha256,
    }
    if conversion.get("passed") is not True or any(conversion.get(k) != v for k, v in bindings.items()):
        raise ValueError("Conversion receipt does not bind source, actual input weights and converted checkpoint")
    report_path = checkpoint / "conversion_report.json"
    if file_sha256(report_path) != value["conversion_report_sha256"]:
        raise ValueError("Initializer conversion report changed")
    report = json.loads(report_path.read_text())
    if (
        report["source_format"] != "openpi_pi05"
        or report["policy_recipe"] != "pi05_base"
        or report["dtype"] != "float32"
        or report["load_unexpected_keys"]
        or sorted(report["load_missing_keys"]) != sorted(report["expected_missing_policy_keys"])
        or sorted(report["unmapped_openpi_keys"]) != sorted(report["expected_unmapped_openpi_keys"])
    ):
        raise ValueError("Initializer is not a complete pi05_base conversion")
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("rlt") or config.get("rlt_actor") or (checkpoint / "initialization.json").exists():
        raise ValueError(
            "Stage1 must initialize from pretrained base, without an existing RLT module or random initializer"
        )
    return {
        "verified": True,
        "receipt_path": str(receipt.resolve()),
        "receipt_sha256": expected,
        "source_family": "pi05_base",
        "bindings": bindings,
        "trust_boundary": "Reviewed receipt attests source origin and conversion; current local bytes are rehashed",
    }
