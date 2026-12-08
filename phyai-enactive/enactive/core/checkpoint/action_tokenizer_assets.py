from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath


BPE_ASSET_DIRECTORIES = {
    "vln_h16_v1": "bpe_assets_vln_h16_v1",
    "pi_native": "bpe_assets_pi_native",
}
DEFAULT_BPE_ASSET = "vln_h16_v1"


def bpe_asset_from_directory(bpe_dir: str | Path) -> str:
    """Return the portable ID for a bundled BPE directory."""

    value = str(bpe_dir)
    basename = PureWindowsPath(value).name if "\\" in value else PurePosixPath(value).name
    for asset, directory in BPE_ASSET_DIRECTORIES.items():
        if basename == directory:
            return asset
    raise ValueError(
        "Cannot serialize an unknown custom BPE asset directory into a checkpoint: "
        f"{basename!r}. Register a portable bpe_asset ID before saving."
    )


def validate_bpe_asset(bpe_asset: str) -> str:
    """Return a canonical asset ID or reject an unknown checkpoint value."""

    asset = str(bpe_asset).strip().lower()
    if asset not in BPE_ASSET_DIRECTORIES:
        raise ValueError(
            f"Unknown bpe_asset={bpe_asset!r}; expected one of {sorted(BPE_ASSET_DIRECTORIES)}"
        )
    return asset


def resolve_bpe_asset_directory(bpe_asset: str, *, package_dir: str | Path) -> str:
    """Resolve a portable BPE asset ID below the tokenizer package directory."""

    asset = validate_bpe_asset(bpe_asset)
    return str(Path(package_dir) / BPE_ASSET_DIRECTORIES[asset])


__all__ = [
    "BPE_ASSET_DIRECTORIES",
    "DEFAULT_BPE_ASSET",
    "bpe_asset_from_directory",
    "resolve_bpe_asset_directory",
    "validate_bpe_asset",
]
