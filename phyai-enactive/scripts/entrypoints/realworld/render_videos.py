#!/usr/bin/env python3
"""(Re)render client videos from a deploy-client output dir.

The unified client writes one folder per instruction (named like the server's
policy-server snapshot folder) containing ``client_frames/*.png`` + ``client_result.json``.
This stitches each into ``<folder>/client_video.mp4`` (instruction / pose / action
overlays), then stitches the completed run into ``client_run_video.mp4``.

    enactive online render-videos --output output/deploy_vlnce
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from enactive.core.common.json_utils import load_json_object  # noqa: E402
from enactive.runtime.client.deploy_media import render_episode_video, render_run_video  # noqa: E402


def _episode_directories(output: Path) -> list[Path]:
    summary = output / "summary.json"
    if not summary.is_file():
        return sorted(frame_dir.parent for frame_dir in output.rglob("client_frames") if frame_dir.is_dir())

    episodes = load_json_object(summary, artifact_name="client summary").get("episodes")
    if not isinstance(episodes, list):
        raise ValueError(f"Expected an episode list in {summary}")
    directories = {}
    for episode in episodes:
        folder = episode.get("folder") if isinstance(episode, dict) else None
        if not isinstance(folder, str) or not folder.strip():
            raise ValueError(f"Expected a non-empty episode folder in {summary}")
        directory = (output / folder).resolve()
        if not directory.is_relative_to(output):
            raise ValueError(f"Episode folder is outside the client output directory: {folder}")
        if (directory / "client_frames").is_dir():
            directories[directory] = None
    return list(directories)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True, help="deploy-client output dir")
    ap.add_argument("--fps", type=float, default=2.0)
    args = ap.parse_args()

    out = Path(args.output).resolve()
    try:
        ep_dirs = _episode_directories(out)
    except ValueError as exc:
        ap.error(str(exc))
    if not ep_dirs:
        print(f"no episode folders with client_frames under {out}")
        return 1
    rendered = 0
    for directory in ep_dirs:
        video = render_episode_video(directory, fps=args.fps)
        print(f"{'ok' if video else 'skip'} {directory.relative_to(out)} -> {video}")
        rendered += video is not None
    episodes = [{"folder": directory.relative_to(out).as_posix()} for directory in ep_dirs]
    aggregate = render_run_video(out, episodes, fps=args.fps)
    print(f"rendered {rendered} episode videos under {out}")
    print(f"{'ok' if aggregate else 'skip'} run video -> {aggregate}")
    return int(aggregate is None)


if __name__ == "__main__":
    raise SystemExit(main())
