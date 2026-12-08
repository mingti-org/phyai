"""Runtime dtype objects serialize identically on old and new Transformers."""

from copy import deepcopy
import json

import pytest
import torch

from enactive.core.common.dtype import configure_parameter_storage_dtypes
from enactive.modeling.models.common.enactive_config import _portable_checkpoint_value
from enactive.modeling.models.layerwise.action_flow.config import ActionFlowConfig


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_materialized_dtype_serializes_without_mutating_runtime_config(tmp_path, dtype):
    config = ActionFlowConfig()
    configure_parameter_storage_dtypes(config, dtype)
    # Include another nested runtime dtype so compatibility does not depend on
    # Transformers recognizing only one particular top-level field name.
    config.dit_config["generator_cfg"]["dtype"] = dtype
    before = deepcopy(config.__dict__)
    payload = json.loads(config.to_json_string(use_diff=False))
    name = str(dtype).removeprefix("torch.")
    assert payload["dtype"] == name
    assert payload["dit_config"]["generator_cfg"]["dtype"] == name
    config.save_pretrained(tmp_path)
    restored = ActionFlowConfig.from_pretrained(tmp_path)
    assert json.loads(restored.to_json_string(use_diff=False))["dtype"] == name
    assert config.__dict__ == before
    assert config.dtype is dtype


def test_portable_dtype_conversion_does_not_stringify_unknown_objects():
    unknown = object()
    payload = {"dtype": torch.float32, "nested": [torch.bfloat16, unknown]}
    converted = _portable_checkpoint_value(payload)
    assert converted["dtype"] == "float32"
    assert converted["nested"][0] == "bfloat16"
    assert converted["nested"][1] is unknown
    with pytest.raises(TypeError):
        json.dumps(converted)
    assert payload["dtype"] is torch.float32
