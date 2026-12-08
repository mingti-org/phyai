#!/usr/bin/env python3
"""Apply the official OpenPI LIBERO transforms to one local parquet frame."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="datasets/openpi/libero")
    parser.add_argument("--tokenizer-model", default="datasets/openpi/paligemma_tokenizer.model")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _decode_lerobot_image(value: dict) -> np.ndarray:
    with Image.open(BytesIO(value["bytes"])) as image:
        uint8 = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return np.transpose(uint8, (2, 0, 1)).astype(np.float32) / 255.0


def main() -> None:
    args = parse_args()
    from openpi import transforms
    from openpi.models import model as model_api
    from openpi.models import tokenizer as tokenizer_api
    from openpi.policies.libero_policy import LiberoInputs
    from openpi.shared.normalize import NormStats

    print("reference_imports_ready", flush=True)

    root = Path(args.dataset).expanduser().resolve()
    episodes = [
        json.loads(line)
        for line in (root / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    index = int(args.index)
    frame = index
    episode = None
    for item in episodes:
        length = int(item["length"])
        if frame < length:
            episode = item
            break
        frame -= length
    if episode is None:
        raise IndexError(index)
    episode_index = int(episode["episode_index"])
    path = root / "data" / f"chunk-{episode_index // 1000:03d}" / f"episode_{episode_index:06d}.parquet"
    table = pq.read_table(path)
    print(f"reference_parquet_ready={path}", flush=True)
    rows = {name: table[name].to_pylist() for name in table.column_names}
    action_indices = [min(frame + step, int(episode["length"]) - 1) for step in range(10)]
    tasks = {
        int(item["task_index"]): str(item["task"])
        for item in (
            json.loads(line)
            for line in (root / "meta" / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    raw = {
        "observation/image": _decode_lerobot_image(rows["image"][frame]),
        "observation/wrist_image": _decode_lerobot_image(rows["wrist_image"][frame]),
        "observation/state": np.asarray(rows["state"][frame], dtype=np.float32),
        "actions": np.asarray([rows["actions"][item] for item in action_indices], dtype=np.float32),
        "prompt": tasks[int(rows["task_index"][frame])],
    }
    data = LiberoInputs(model_type=model_api.ModelType.PI05)(raw)
    stats_payload = json.loads((root / "meta" / "openpi_norm_stats.json").read_text(encoding="utf-8"))["norm_stats"]
    stats = {
        key: NormStats(**{name: np.asarray(value, dtype=np.float32) for name, value in block.items()})
        for key, block in stats_payload.items()
    }
    data = transforms.Normalize(stats, use_quantiles=True)(data)
    print("reference_normalization_ready", flush=True)
    data = transforms.ResizeImages(224, 224)(data)
    print("reference_resize_ready", flush=True)

    cache = Path(os.environ["OPENPI_DATA_HOME"]).expanduser().resolve()
    cached_tokenizer = cache / "big_vision" / "paligemma_tokenizer.model"
    cached_tokenizer.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(args.tokenizer_model).expanduser().resolve(), cached_tokenizer)
    data = transforms.TokenizePrompt(tokenizer_api.PaligemmaTokenizer(200), discrete_state_input=False)(data)
    print("reference_tokenizer_ready", flush=True)
    data = transforms.PadStatesAndActions(32)(data)
    np.savez_compressed(
        Path(args.output).expanduser().resolve(),
        state=np.asarray(data["state"]),
        actions=np.asarray(data["actions"]),
        base_0_rgb=np.transpose(np.asarray(data["image"]["base_0_rgb"]), (2, 0, 1)),
        left_wrist_0_rgb=np.transpose(np.asarray(data["image"]["left_wrist_0_rgb"]), (2, 0, 1)),
        right_wrist_0_rgb=np.transpose(np.asarray(data["image"]["right_wrist_0_rgb"]), (2, 0, 1)),
        tokenized_prompt=np.asarray(data["tokenized_prompt"]),
        tokenized_prompt_mask=np.asarray(data["tokenized_prompt_mask"]),
    )
    print(f"reference_output={Path(args.output).expanduser().resolve()}", flush=True)


if __name__ == "__main__":
    main()
