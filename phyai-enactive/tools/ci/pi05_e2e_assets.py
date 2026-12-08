"""Download the pinned, disjoint real LIBERO episodes used by GPU acceptance."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from tools.openpi.download_openpi_libero import (
    DATASET_REVISION,
    OPENPI_NORM_STATS_URL,
    PALIGEMMA_TOKENIZER_URL,
    RESOLVE_ROOT,
    _download_file,
    _episode_path,
)


LIBERO_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
SIMULATOR_VERSIONS = {
    "numpy": "1.26.4", "robosuite": "1.4.1", "mujoco": "3.2.3",
    "torch": "2.5.1+cpu", "numba": "0.59.1", "bddl": "1.0.1",
}
TASK = "pick up the black bowl between the plate and the ramekin and place it on the plate"
FILE_HASHES = {
    "meta/info.json": "77c0da93c67960bac803a8ea25dabf380d752c26c1d91c54151121dd10e7d82f",
    "meta/stats.json": "1fe6c2d548a7998394488ae68bc2be46a51c8cd3798af6ab74fff79f8b20e293",
    "meta/tasks.jsonl": "e72ef3cf7ca7a3abe70b3e142a0d1acf2719d2a3f27598869092cc4f1762bb99",
    "meta/episodes.jsonl": "0479a2ced6117700e4638a1da54dccd9f60ae5f47485ea6d91390c869befcf08",
    "meta/openpi_norm_stats.json": "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84",
    "paligemma_tokenizer.model": "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6",
    "data/chunk-001/episode_001272.parquet": "ca13795f554eacaeea1e60e2407a4402bf37af937757781609ae1ec66d86354f",
    "data/chunk-001/episode_001273.parquet": "2b94ec65e0780d34c91b86527736485373eed53315809a5f2a04942a04f9619f",
}
SPLITS = {
    "train": {"episode_index": 1272, "frames": 84, "frame_indices": list(range(8))},
    "heldout": {"episode_index": 1273, "frames": 85, "frame_indices": [0, 10, 20]},
}


# All complete demonstrations of the pinned task; held-out episode IDs remain fixed.
LEARNING_SPLITS = {
    "train": (
        1272, 1275, 1282, 1300, 1327, 1330, 1344, 1347, 1352, 1368, 1379, 1382, 1450,
        1491, 1493, 1500, 1504, 1506, 1517, 1527, 1532, 1560, 1563, 1567, 1568, 1574,
        1579, 1583, 1589, 1597, 1602, 1615, 1617, 1642, 1660, 1669, 1672, 1679,
    ),
    "dev": (1395, 1397, 1401),
    "actor_holdout": (1410, 1425, 1449),
    "external_holdout": (1273,),
}
LEARNING_EPISODES = {
    1272: (84, "ca13795f554eacaeea1e60e2407a4402bf37af937757781609ae1ec66d86354f"),
    1273: (85, "2b94ec65e0780d34c91b86527736485373eed53315809a5f2a04942a04f9619f"),
    1275: (128, "39839384ebb28809c7ba66243a309d916ed9dc5a9ed3a25885d943cce7bb852b"),
    1282: (84, "9f80ec1c5dd72aaf194425d3813909c7cf47feca9806a0d5d5b57df50658e0be"),
    1300: (102, "11b41ddb5259d2ba7a643861882720b07f69c622b74043d4f56affc359bc8c0e"),
    1327: (124, "9b7e8cf949960e36b47fdfadba802f1f3b00ced1f7e47fb3c9863d82cb212735"),
    1330: (168, "ebdc33467da4d107e748793922ebb60dff7e5db5849a154f7a754cc06728fefa"),
    1344: (112, "e4b7facb51e5b455ec47427ddd7ae0eed2254e1ae0ed5e1840994e5fae071782"),
    1347: (92, "831effd01f1fb4d884c12c08aff6479ce2adb8d37d5f32b735ed3d22802be85b"),
    1352: (96, "0a571751372a003169465578a8628e6024c9d16e61c949f300ab7ef2fcc2d343"),
    1368: (88, "90d2a2b3f385c3bc2f7d6bec323eb47d9a31e51ac47c9a43cf45f6c7616fa99e"),
    1379: (75, "dd4988577e11b3ee7b99f6199a4b38929d9896fac9776185d2ea3867ee391441"),
    1382: (121, "ab6b4e023739fb3c6e0fdf45e41c15ebe8988054032f558b0025b3585efdd72f"),
    1395: (87, "38b89ad46fc8edacb96e81f93d3e9e4d9721f98f8736d77ef120693346790ead"),
    1397: (95, "1ab2d071c4d99b2b22614b2fb6355f2cb722d4defd2d276411f27e6757325622"),
    1401: (89, "5895162b0c3ad6b8cd2a34cc42558cd2206b26eb515a03c0ceaced4109df692f"),
    1410: (89, "f0acb5b316b7af5b1d97a530ac61f377289e9a38e34f0418df490423c54be19b"),
    1425: (86, "3b3f1a141c7ddeced3d1f1dae84e452dc8dcd9ad2059377c9f21dc187b2d79f0"),
    1449: (93, "ceb71521f848c582cf2e913aafc9cf58da77cf4126e5c6148ce8e90ecd10b954"),
    1450: (92, "dae3439de6c30bb68bc77fe2f7fa70b7f67faa6d49ec496dd44d0ee8add88200"),
    1491: (100, "8bef55eecf9e489594d1cfe632ffb099a8e34491614c47a2a007725f507b9b65"),
    1493: (84, "63ab255daeeb46a879a70039e3cc4e7c973a2d58a5db33594f4037aecaffc8f4"),
    1500: (91, "715b10ad2c9ca465db08f9f0be986f452c029eaac9afaee7b2b9d311dc9e5268"),
    1504: (89, "9f373cd7816baec662259824f555f7cb624f6766e1548da07c141902939b8eec"),
    1506: (79, "655846f1ff71af3b0f107db98d225a026b2ba9444bfa24b101fa7e20b208fe71"),
    1517: (127, "684ca2eeca580293b90e12b33216fcb1a1dcc0b0a4725623425bbc8b164d2a66"),
    1527: (134, "a9c905cf99c12071345ebb1d9fdc2400ccaa2ea72f0a7ab2a9458aea0c1ecca2"),
    1532: (96, "37a29fe27bc03ce40d5e7ca75db4f1fea42913f8200e7194a12f92fb97cd834e"),
    1560: (105, "6de5c23c1aeeaa319f9748d6ea70b34dd6c3fb6e6313a6659f61441ae938c44f"),
    1563: (151, "99fc64ea7b30e11c36756a35fdaaab3db3ba3c0fa244bbd8af22b6caa4e10e16"),
    1567: (92, "791662d9f65da971ae70c8555a2f344080f60d40b0616bc073dc170ffc3a0224"),
    1568: (92, "9d224f9cbc996612edcf35f1656001ff5b190620e9b25aba99a5dde6e867652d"),
    1574: (105, "96e20f2b222150da95c0d37b8d1497240b4bc6fa5a0e5458835f178e961bad1e"),
    1579: (108, "b77eb79be1b914f692fa827f210e27b9a95f01b2ea83e4c02de10b2c5bb5007d"),
    1583: (97, "16d49719a4bc380054888a702b1675ca8959172147a5ada5eac813647cc080f0"),
    1589: (93, "26fa64c37e1697006fa38821868e854e33150273d1cd864d18af20f2178b0fdc"),
    1597: (96, "754abb8082bac91013345ada36d42309eee1dc89fd93f7348dafa1b7f87d13ed"),
    1602: (95, "c045c9cd9b5133e029a56ec53cc8d1d825882418c27b77920644e59c781c55d6"),
    1615: (90, "39936f33b30214dddd349ad45e24c9bbb19ea387c36fb3f6cf691ae142e4c4d1"),
    1617: (92, "86c582e3c7252a743830e7494179c915610feaa29f9b20d5aa48f4a2e0433dcf"),
    1642: (90, "b1eed9720aa805fa2dcf5a65d4a862f447c7276403bd32110a44edde7140b2a0"),
    1660: (92, "114c7257ff1caafd463026dcf5e4cac6f91c20eca3b450563057f7f508afa194"),
    1669: (98, "3873ae1fa03f37e5e50fd7a2bb8bb9c65ea8ba8829c0c34cb3438a76cf8e4ee1"),
    1672: (113, "982ba3d68fddde1025502ce52feabfb4900693bd60f695b88b33ae7d48209196"),
    1679: (88, "716e0a63f1ebc5b2402bf56d3af73849e99c50f03ba4d3cd90b7d7b769236840"),
}
LEARNING_INITIAL_STATES = {
    "path": "libero/libero/init_files/libero_spatial/"
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.pruned_init",
    "sha256": "cbbc73792ce546c9bec181fd328a411d3183074840b282671dee481511381d0a",
    "count": 50,
    "state_width": 92,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_libero_environment(root: Path, python: Path) -> dict:
    """Reject a changed simulator implementation before comparing policy runs."""
    root, python = root.expanduser().resolve(), python.expanduser().absolute()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != LIBERO_REVISION:
        raise ValueError(f"LIBERO revision must be {LIBERO_REVISION}; got {revision}")
    subprocess.run(["git", "-C", str(root), "diff", "--exit-code", "HEAD", "--"], check=True)
    probe = (
        "import importlib.metadata as m,json,platform; "
        "print(json.dumps({'python': platform.python_version(), "
        "'packages': {d.metadata['Name'].lower(): d.version for d in m.distributions()}}))"
    )
    environment = json.loads(subprocess.check_output([str(python), "-c", probe], text=True))
    for package, expected in SIMULATOR_VERSIONS.items():
        actual = environment["packages"].get(package)
        if actual != expected:
            raise ValueError(f"LIBERO environment requires {package}=={expected}; got {actual}")
    return {"root": str(root), "executable": str(python), "revision": revision, **environment}


def _download(url: str, destination: Path, digest: str) -> None:
    """Verify cached and downloaded bytes; never accept a changed upstream asset."""
    if destination.exists():
        if sha256(destination) != digest:
            raise ValueError(f"Pinned asset checksum mismatch: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    try:
        _download_file(url, destination)
        if sha256(destination) != digest:
            destination.unlink()
            raise ValueError(f"Pinned asset checksum mismatch: {url}")
    finally:
        partial.unlink(missing_ok=True)


def _source_files(source: Path, hashes: dict[str, str]) -> dict:
    files = {}
    for relative, digest in sorted(hashes.items()):
        url = {
            "meta/openpi_norm_stats.json": OPENPI_NORM_STATS_URL,
            "paligemma_tokenizer.model": PALIGEMMA_TOKENIZER_URL,
        }.get(relative, f"{RESOLVE_ROOT}/{relative}")
        destination = source / relative
        _download(url, destination, digest)
        files[relative] = {"url": url, "sha256": digest, "bytes": destination.stat().st_size}
    return files


def _write_split(source: Path, split_root: Path, episode_ids: tuple[int, ...], *,
                 normalization: Path | None = None) -> None:
    expected = {_episode_path(split_root, episode) for episode in episode_ids}
    extra = set((split_root / "data").glob("**/*.parquet")) - expected
    if extra:
        raise ValueError(f"Unexpected episodes would contaminate {split_root.name}: {sorted(extra)}")
    # Published metadata stays intact; the canonical adapter accepts these
    # complete local episodes with require_all_episodes=False.
    paths = [source / key for key in sorted(FILE_HASHES) if key.startswith("meta/")]
    paths += [_episode_path(source, i) for i in episode_ids]
    for path in paths:
        destination = split_root / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    if normalization is not None:
        shutil.copyfile(normalization, split_root / "meta/openpi_norm_stats.json")


def prepare_assets(root: Path) -> dict:
    """Return a manifest for immutable source bytes and isolated episode splits."""
    import pyarrow.parquet as pq

    root = root.expanduser().resolve()
    source = root / "source"
    files = _source_files(source, FILE_HASHES)
    metadata = [json.loads(line) for line in (source / "meta/episodes.jsonl").read_text().splitlines()]
    episodes = {item["episode_index"]: item for item in metadata}
    splits = {}
    for name, selection in SPLITS.items():
        episode = selection["episode_index"]
        relative = f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet"
        table = pq.read_table(source / relative, columns=["episode_index", "frame_index", "task_index"])
        task_indices = set(table["task_index"].to_pylist())
        if (
            episodes[episode]["tasks"] != [TASK]
            or episodes[episode]["length"] != selection["frames"]
            or table.num_rows != selection["frames"]
            or set(table["episode_index"].to_pylist()) != {episode}
            or table["frame_index"].to_pylist() != list(range(selection["frames"]))
            or len(task_indices) != 1
        ):
            raise ValueError(f"Pinned LIBERO episode identity changed: {episode}")

        split_root = root / name
        _write_split(source, split_root, (episode,))
        splits[name] = {
            **selection,
            "root": str(split_root),
            "task_index": next(iter(task_indices)),
            "samples": [{"episode_index": episode, "frame_index": i} for i in selection["frame_indices"]],
        }

    manifest = {
        "schema": "enactive.pi05-e2e-assets.v1",
        "dataset": "physical-intelligence/libero",
        "dataset_revision": DATASET_REVISION,
        "libero_revision": LIBERO_REVISION,
        "task": TASK,
        "suite": "libero_spatial",
        "task_id": 0,
        "tokenizer": str(source / "paligemma_tokenizer.model"),
        "files": files,
        "splits": splits,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def prepare_learning_assets(root: Path, *, libero_root: Path | None = None) -> dict:
    """Prepare complete task-0 demonstrations with training-only normalization.

    This opt-in recipe leaves the four-step smoke fixture unchanged. Returned
    split roots use the canonical LIBERO adapter with require_all_episodes=False.
    SDK trial ranges are separate from RL collection; demonstration initial
    states have no published mapping to those SDK trial IDs.
    """
    import numpy as np
    import pyarrow.parquet as pq

    from enactive.data.trajectory.sharded.stats import RunningStats

    root = root.expanduser().resolve()
    source = root / "source"
    hashes = {key: value for key, value in FILE_HASHES.items() if not key.startswith("data/")}
    hashes.update({str(_episode_path(Path(), episode)): digest
                   for episode, (_, digest) in LEARNING_EPISODES.items()})
    files = _source_files(source, hashes)
    metadata = {item["episode_index"]: item for item in (
        json.loads(line) for line in (source / "meta/episodes.jsonl").read_text().splitlines())}
    tasks = {item["task_index"]: item["task"] for item in (
        json.loads(line) for line in (source / "meta/tasks.jsonl").read_text().splitlines())}
    if tasks.get(34) != TASK:
        raise ValueError("Pinned LIBERO task identity changed: 34")
    stats = {name: RunningStats() for name in ("state", "actions")}
    for episode, (frames, _) in sorted(LEARNING_EPISODES.items()):
        path = _episode_path(source, episode)
        table = pq.read_table(path, columns=["episode_index", "frame_index", "task_index", *stats])
        if (metadata[episode]["tasks"] != [TASK] or metadata[episode]["length"] != frames
                or table.num_rows != frames or table["frame_index"].to_pylist() != list(range(frames))
                or set(table["episode_index"].to_pylist()) != {episode}
                or set(table["task_index"].to_pylist()) != {34}):
            raise ValueError(f"Pinned LIBERO episode identity changed: {episode}")
        for key, width in (("state", 8), ("actions", 7)):
            values = np.asarray(table[key].to_pylist(), dtype=np.float64)
            if values.shape != (frames, width) or not np.isfinite(values).all():
                raise ValueError(f"Invalid LIBERO {key} values: episode {episode}")
            if episode in LEARNING_SPLITS["train"]:
                stats[key].update(values)
        files[str(path.relative_to(source))].update(frames=frames, task_index=34)

    norm_payload = {"norm_stats": {name: {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in running.get_statistics().items()
    } for name, running in stats.items()}}
    norm_path = root / "train-only-norm-stats.json"
    norm_path.write_text(json.dumps(norm_payload, indent=2, allow_nan=False) + "\n")
    splits = {}
    for name, episodes in LEARNING_SPLITS.items():
        split_root = root / name
        _write_split(source, split_root, episodes, normalization=norm_path)
        splits[name] = {"root": str(split_root), "episode_ids": list(episodes),
                        "frames": sum(LEARNING_EPISODES[i][0] for i in episodes)}

    initial_states = {**LEARNING_INITIAL_STATES, "verified_local": False}
    if libero_root is not None:
        path = libero_root.expanduser().resolve() / LEARNING_INITIAL_STATES["path"]
        if sha256(path) != LEARNING_INITIAL_STATES["sha256"]:
            raise ValueError(f"Pinned LIBERO initial-state checksum mismatch: {path}")
        initial_states["verified_local"] = True
    manifest = {
        "schema": "enactive.pi05-learning-assets.v1",
        "dataset": "physical-intelligence/libero", "dataset_revision": DATASET_REVISION,
        "libero_revision": LIBERO_REVISION, "task": TASK, "suite": "libero_spatial", "task_id": 0,
        "tokenizer": str(source / "paligemma_tokenizer.model"), "files": files, "splits": splits,
        "normalization": {"path": str(norm_path), "sha256": sha256(norm_path),
                          "training_episode_ids": list(LEARNING_SPLITS["train"]),
                          "method": "RunningStats over every complete training frame, ordered by episode ID"},
        "closed_loop": {"trials_per_task": 50, "initial_states": initial_states,
                        "rl_collection": list(range(30)), "development": list(range(30, 40)),
                        "final": list(range(40, 50)),
                        "demonstration_state_disjointness": "unknown: source has no SDK initial-state mapping"},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--recipe", choices=("smoke", "learning"), default="smoke",
                        help="smoke: existing two episodes; learning: 45 complete episodes (38 train) with train-only stats")
    parser.add_argument("--libero-root", type=Path,
                        help="Optionally verify the pinned SDK initial-state asset for the learning recipe")
    args = parser.parse_args()
    if args.libero_root is not None and args.recipe != "learning":
        parser.error("--libero-root is only used by --recipe learning")
    manifest = (prepare_learning_assets(args.root, libero_root=args.libero_root)
                if args.recipe == "learning" else prepare_assets(args.root))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
