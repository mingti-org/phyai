"""Waypoint text keeps its numeric contract when a recipe is checkpoint-local."""

import builtins
import json
from pathlib import Path
import re
import shutil

import numpy as np
import pytest
import torch

from enactive.core.checkpoint.loading import resolve_prompt_path
from enactive.core.prompt.config import load_prompt_adapter
from enactive.core.prompt.coordinates import DIRECTIONAL_CENTIMETERS_REGEX, format_directional_centimeters


@pytest.mark.parametrize("tensor", [np.array, torch.tensor])
@pytest.mark.parametrize("point,expected", [
    ([1.25, -0.3, 0.5], "longitudinal: 125 cm <forward>; lateral: 30 cm <right>; vertical: 50 cm <up>;"),
    ([-1.25, 0.3, -0.5], "longitudinal: 125 cm <backward>; lateral: 30 cm <left>; vertical: 50 cm <down>;"),
    ([-0.0, 0.0, -0.0], "longitudinal: 0 cm <forward>; lateral: 0 cm <left>; vertical: 0 cm <up>;"),
    ([-0.0049, 0.005, -0.015], "longitudinal: 0 cm <backward>; lateral: 0 cm <left>; vertical: 2 cm <down>;"),
])
def test_directional_centimeters_preserve_sign_and_rounding(tensor, point, expected):
    rendered = format_directional_centimeters(tensor(point))
    assert rendered == expected
    assert re.fullmatch(DIRECTIONAL_CENTIMETERS_REGEX, rendered)
    assert re.fullmatch(DIRECTIONAL_CENTIMETERS_REGEX, rendered.replace("<", "").replace(">", ""))


@pytest.mark.parametrize("recipe", [
    "cot_4img", "archived_cot_4img", "cot_summary_4img", "cot_progress_4img",
    "nothink_directional_cm_2img", "nothink_directional_cm_8img",
])
def test_checkpoint_local_coordinate_recipe_needs_no_sibling_recipe(tmp_path, monkeypatch, recipe):
    shutil.copyfile(Path("scripts/configs/prompts") / f"{recipe}.py", tmp_path / "recipe.py")
    (tmp_path / "config.json").write_text(json.dumps({"prompt_path": "recipe.py"}))
    path, _ = resolve_prompt_path(tmp_path, env_var=None, require_checkpoint=False)
    assert Path(path) == tmp_path / "recipe.py"

    original_import = builtins.__import__

    def without_source_recipes(name, *args, **kwargs):
        if name == "scripts" or name.startswith("scripts."):
            raise AssertionError(f"Checkpoint-local recipe imported source recipe: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_source_recipes)
    adapter = load_prompt_adapter(path)
    module = adapter.prompt_module
    assert module.COORDINATE_REGEX == DIRECTIONAL_CENTIMETERS_REGEX
    point = torch.tensor([1.25, -0.3, -0.0])
    coordinates = "longitudinal: 125 cm <forward>; lateral: 30 cm <right>; vertical: 0 cm <up>;"
    if recipe.startswith("nothink"):
        assert module.format_point(point, cot="reason", include_answer=True) == coordinates
        assert module.format_point(point, cot="reason", include_answer=False) == "reason"
    else:
        kwargs = {"cot_summary": " "} if recipe in {"cot_summary_4img", "cot_progress_4img"} else {}
        label = ("<summary> </summary>" if kwargs else "") + "<think>reason</think>"
        assert module.format_point(point, cot="reason", include_answer=True, **kwargs) == label + coordinates
        assert module.format_point(point, cot="reason", include_answer=False, **kwargs) == label
