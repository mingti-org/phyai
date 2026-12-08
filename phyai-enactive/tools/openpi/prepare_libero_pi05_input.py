#!/usr/bin/env python3
from __future__ import annotations

import argparse
from io import BytesIO
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import jax
import numpy as np
from PIL import Image
import sentencepiece


DATASET = "physical-intelligence/libero"
DATASET_REVISION = "a4336d589d589045d1c56423ffdf3b88a0e19b1f"
FIRST_ROWS_URL = (
    "https://datasets-server.huggingface.co/first-rows"
    "?dataset=physical-intelligence%2Flibero&config=default&split=train"
)
TASKS_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/meta/tasks.jsonl"
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _read_bytes(source: str) -> bytes:
    path = Path(source).expanduser()
    if path.is_file():
        return path.read_bytes()
    with urlopen(source, timeout=60) as response:  # noqa: S310 - explicit official HTTPS inputs
        return response.read()


def _load_json(source: str) -> dict:
    return json.loads(_read_bytes(source))


def _task_prompt(source: str, task_index: int) -> str:
    for line in _read_bytes(source).decode("utf-8").splitlines():
        item = json.loads(line)
        if int(item["task_index"]) == task_index:
            return str(item["task"])
    raise KeyError(f"task_index={task_index} not found in {source}")


def _row(rows: dict, row_index: int) -> dict:
    for item in rows["rows"]:
        if int(item["row_idx"]) == row_index:
            return item["row"]
    raise KeyError(f"row_idx={row_index} is not present in the Data Studio response")


def _decode_rgb(payload: bytes) -> np.ndarray:
    with Image.open(BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _resize_like_openpi(image: np.ndarray, height: int = 224, width: int = 224) -> np.ndarray:
    """Match openpi.shared.image_tools.resize_with_pad for uint8 inference images."""

    cur_height, cur_width = image.shape[:2]
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized = jax.image.resize(
        image[None],
        (1, resized_height, resized_width, image.shape[2]),
        method=jax.image.ResizeMethod.LINEAR,
    )
    resized = np.asarray(jax.numpy.round(resized).clip(0, 255), dtype=np.uint8)[0]
    pad_h0, remainder_h = divmod(height - resized_height, 2)
    pad_w0, remainder_w = divmod(width - resized_width, 2)
    resized = np.pad(
        resized,
        (
            (pad_h0, pad_h0 + remainder_h),
            (pad_w0, pad_w0 + remainder_w),
            (0, 0),
        ),
        constant_values=0,
    )
    normalized = resized.astype(np.float32) / 255.0 * 2.0 - 1.0
    return np.transpose(normalized, (2, 0, 1))[None]


def _tokenize(
    tokenizer_model: Path,
    prompt: str,
    state: np.ndarray,
    *,
    max_token_len: int,
    discrete_state_input: bool,
) -> tuple[np.ndarray, np.ndarray, str]:
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_model))
    cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
    if discrete_state_input:
        discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        state_text = " ".join(map(str, discretized_state))
        full_prompt = f"Task: {cleaned}, State: {state_text};\nAction: "
        tokens = tokenizer.encode(full_prompt, add_bos=True)
    else:
        full_prompt = f"{cleaned}\n"
        tokens = tokenizer.encode(cleaned, add_bos=True) + tokenizer.encode("\n")
    tokens = tokens[:max_token_len]
    mask = np.zeros(max_token_len, dtype=np.bool_)
    mask[: len(tokens)] = True
    padded = np.zeros(max_token_len, dtype=np.int64)
    padded[: len(tokens)] = tokens
    return padded[None], mask[None], full_prompt


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _asset_revision(url: str) -> str | None:
    match = re.search(r"/--/([0-9a-f]{40})/--/", url)
    return match.group(1) if match else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a real Physical Intelligence LIBERO row for OpenPI/LayerwiseModel end-to-end parity."
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer-model", required=True)
    parser.add_argument("--rows-json", default=FIRST_ROWS_URL)
    parser.add_argument("--tasks-jsonl", default=TASKS_URL)
    parser.add_argument("--row-index", type=int, default=0)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--action-horizon", type=int, required=True)
    parser.add_argument("--action-dim", type=int, default=32)
    parser.add_argument("--max-token-len", type=int, default=200)
    parser.add_argument("--discrete-state-input", action="store_true")
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--save-images-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.action_horizon <= 0 or args.action_dim < 8 or args.max_token_len <= 0:
        raise ValueError("action horizon, action dimension, and max token length are invalid")

    rows = _load_json(args.rows_json)
    row = _row(rows, args.row_index)
    task_index = int(row["task_index"])
    prompt = args.prompt or _task_prompt(args.tasks_jsonl, task_index)
    base_payload = _read_bytes(row["image"]["src"])
    wrist_payload = _read_bytes(row["wrist_image"]["src"])
    base_image = _decode_rgb(base_payload)
    wrist_image = _decode_rgb(wrist_payload)

    save_images_dir = (
        Path(args.save_images_dir).expanduser().resolve()
        if args.save_images_dir
        else Path(args.output).expanduser().resolve().parent / "libero_sample"
    )
    save_images_dir.mkdir(parents=True, exist_ok=True)
    (save_images_dir / "base_0_rgb.jpg").write_bytes(base_payload)
    (save_images_dir / "left_wrist_0_rgb.jpg").write_bytes(wrist_payload)

    state_8d = np.asarray(row["state"], dtype=np.float32)
    state = np.pad(state_8d, (0, args.action_dim - state_8d.shape[0]))[None]
    tokenizer_model = Path(args.tokenizer_model).expanduser().resolve()
    if not tokenizer_model.is_file():
        raise FileNotFoundError(tokenizer_model)
    tokens, token_mask, full_prompt = _tokenize(
        tokenizer_model,
        prompt,
        state_8d,
        max_token_len=args.max_token_len,
        discrete_state_input=args.discrete_state_input,
    )

    base = _resize_like_openpi(base_image)
    wrist = _resize_like_openpi(wrist_image)
    right_wrist = np.full_like(base, -1.0)
    rng = np.random.default_rng(args.seed)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        contract=np.asarray("enactive.openpi.pi05.model-input.v1"),
        source_dataset=np.asarray(DATASET),
        source_revision=np.asarray(_asset_revision(row["image"]["src"]) or DATASET_REVISION),
        source_config=np.asarray(str(rows["config"])),
        source_split=np.asarray(str(rows["split"])),
        source_row_index=np.asarray(args.row_index, dtype=np.int64),
        source_episode_index=np.asarray(row["episode_index"], dtype=np.int64),
        source_frame_index=np.asarray(row["frame_index"], dtype=np.int64),
        source_task_index=np.asarray(task_index, dtype=np.int64),
        source_base_image_sha256=np.asarray(_sha256(base_payload)),
        source_wrist_image_sha256=np.asarray(_sha256(wrist_payload)),
        prompt=np.asarray(prompt),
        tokenized_full_prompt=np.asarray(full_prompt),
        discrete_state_input=np.asarray(args.discrete_state_input),
        seed=np.asarray(args.seed, dtype=np.int64),
        base_0_rgb=base,
        left_wrist_0_rgb=wrist,
        right_wrist_0_rgb=right_wrist,
        image_mask_base_0_rgb=np.asarray([True]),
        image_mask_left_wrist_0_rgb=np.asarray([True]),
        image_mask_right_wrist_0_rgb=np.asarray([False]),
        state=state,
        raw_state=state_8d[None],
        tokenized_prompt=tokens,
        tokenized_prompt_mask=token_mask,
        noise=rng.standard_normal(size=(1, args.action_horizon, args.action_dim), dtype=np.float32),
    )
    print(f"saved_input={output}")
    print(f"source={DATASET}@{_asset_revision(row['image']['src']) or DATASET_REVISION}:train[{args.row_index}]")
    print(f"prompt={prompt}")
    print(f"token_count={int(token_mask.sum())}")
    print(f"saved_images={save_images_dir}")


if __name__ == "__main__":
    main()
