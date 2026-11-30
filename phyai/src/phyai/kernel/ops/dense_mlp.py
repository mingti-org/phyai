"""Dense MLP composition and the Pi0.5 BF16 first-projection/GELU fusion."""

from phyai.kernel.facts import attrs, device, dtype, lib, model, shape
from phyai.kernel.opspec import Impl, OpSpec, Priority
from phyai.kernel.predicate import all_of, any_of
from phyai.kernel.registry import Catalog


DENSE_MLP = OpSpec(
    name="dense_mlp",
    dims=("tokens", "hidden", "intermediate"),
    dtypes=("input", "weight"),
    optional_dtypes=("bias",),
    attributes=("activation", "gated", "bias", "compatible"),
    signature="(mlp, x) -> Tensor",
)

THOR_PROJECTION = "phyai_kernel.dense_mlp.sm110"


def _reference(facts, params):
    from phyai.layers.mlp.dense_mlp import DenseMLP

    return DenseMLP.forward


def _thor(facts, params):
    if params:
        from phyai.kernel.policy import PolicyError

        raise PolicyError(f"{THOR_PROJECTION} has no configurable parameters")
    from phyai_kernel.cuda.sm110.fusion import DenseMLPFusion

    return DenseMLPFusion(facts)


def register(catalog: Catalog) -> None:
    catalog.register_op(DENSE_MLP)
    catalog.register_many(
        (
            Impl(
                kernel_id="torch.dense_mlp",
                op=DENSE_MLP.name,
                reference=True,
                priority=Priority.REFERENCE,
                when=dtype.input.is_set(),
                prepare=_reference,
            ),
            Impl(
                kernel_id=THOR_PROJECTION,
                op=DENSE_MLP.name,
                priority=Priority.GENERAL,
                when=all_of(
                    model.family == "pi05",
                    device.vendor == "nvidia",
                    device.arch == "sm110",
                    lib.has("phyai_kernel"),
                    lib.has("flashinfer"),
                    attrs.compatible,
                    attrs.activation == "gelu",
                    dtype.input == "bf16",
                    dtype.weight == "bf16",
                    any_of(
                        all_of(
                            shape.tokens == 512,
                            shape.hidden == 1152,
                            shape.intermediate == 4304,
                            attrs.gated == False,
                            attrs.bias,
                            dtype.bias == "bf16",
                        ),
                        all_of(
                            shape.tokens.in_({528, 560, 624, 712}),
                            shape.hidden == 2048,
                            shape.intermediate == 16384,
                            attrs.gated,
                            attrs.bias == False,
                        ),
                    ),
                ),
                prepare=_thor,
            ),
        )
    )
