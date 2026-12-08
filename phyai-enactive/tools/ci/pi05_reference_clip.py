"""Translate captured upstream flat layouts into the CI clipping contract.

External naming and checkpoint layout conversion belong to this comparison
adapter, never to Enactive model or operator selection.
"""

from __future__ import annotations

import torch


def canonical_pieces(name, shape, dtype):
    from rlinf.utils.ckpt_convertor.openpi.openpi_rlinf_to_openpi_pytorch import new_to_old_state_dict
    from tools.openpi.pi05_mapper import map_openpi_pi05_full_state_dict

    tensor = torch.empty(shape, device="meta", dtype=dtype)
    if name.startswith("rlt_module."):
        mapped = {name: tensor}
    else:
        mapped, receipt = map_openpi_pi05_full_state_dict(
            new_to_old_state_dict({name: tensor}, action_expert_uses_adarms=True),
            strict_unmapped=True,
        )
        if receipt.unmapped:
            raise ValueError(f"Unmapped reference parameter: {name}")
    # The converter emits a tied lm_head alias. It is not a second flat slice.
    mapped.pop("understander.lm_head.weight", None)
    if not mapped or sum(value.numel() for value in mapped.values()) != tensor.numel():
        raise ValueError(f"Non-bijective reference parameter mapping: {name}")
    # Upstream stores MLP matrices transposed, and gate/up in this order in
    # one 3-D parameter. Preserve that scalar traversal, not just its L2 value.
    transposed = ".mlps." in name and name.endswith((".w_gating", ".w_linear"))
    pieces = []
    for key, value in mapped.items():
        piece = {"name": key, "shape": list(value.shape)}
        if transposed:
            if value.ndim != 2:
                raise ValueError(f"Unsupported reference MLP layout: {name}")
            piece["permute"] = [1, 0]
        pieces.append(piece)
    return pieces


def convert_contract(reference):
    if reference.get("version") != 1:
        raise ValueError("Unsupported reference flat manifest version")
    groups = []
    for source in reference["groups"]:
        dtype = getattr(torch, source["dtype"].removeprefix("torch."))
        pieces = []
        for parameter in source["parameters"]:
            pieces.extend(canonical_pieces(parameter["name"], parameter["shape"], dtype))
        groups.append({"owner": source["owner"], "dtype": source["dtype"], "numel": source["numel"], "pieces": pieces})
    return {
        "version": 1,
        "groups": groups,
        "inactive_extras": [
            "generator.flow_model.state_proj.weight",
            "generator.flow_model.state_proj.bias",
        ],
    }
