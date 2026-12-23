# Orin INT8 kernels and retained PI0.5 integration reference

**Draft for code review. Current `main` integration is not qualified.**

This directory collects the Orin INT8 operators and the integration used by
an independently validated PI0.5 deployment. It leaves shared framework code
and default kernel policies unchanged. Review the kernels, numerical
contracts, dispatch choices and integration approach here before porting the
engine adapter to current `main`.

## Compatibility

The deployment and portable-source migration used PyTorch 2.6, CUDA 12.6,
Triton 3.0.0 and a separate PhyAI source snapshot. Current `main` at
`39ca3c7578f1eed774089d18b748a9ae64827eb9` pins PyTorch 2.11, renamed the scheduler module and changed
engine configuration and runtime interfaces. This draft does not claim that
the full-model adapter works on that revision. `UPSTREAM_REVIEW.json` records
these checks.

A source fingerprint gate rejects an unqualified framework before importing
torch from the model CLI, building operators or mutating an engine. It is
intentional that the following CPU-only command exits with code 2 on current
`main`:

```bash
PYTHONPATH=examples/pi05/orin_int8 python -m phyai_orin_int8 \
  --check-source --source-root phyai/src/phyai
```

Do not update the qualified hashes just to bypass the gate. Port and validate
the integration first. The gate checks source identity only; hardware and
toolchain checks still run on the qualified inference path.

## Components for review

| Part | Retained implementation |
| --- | --- |
| Text/prefix and action expert | 144 INT8 W8A8 projections |
| Vision MLP | 54 INT8 projections; vision attention stays BF16 |
| GEMM | Shape-specific CUTLASS INT8 kernels, including M10 expert dispatch |
| Producers | Norm/activation and rowwise INT8 quantization fusion |
| Data movement | Packed QKV, RoPE and direct KV writes |
| Expert | Residual/AdaRMSNorm/quantization fusion |

The integration expects batch1, two 224x224 views, action horizon10, ten
Euler steps and prefix buckets M528/M560. It owns persistent outputs and
scratch buffers. Calls must be serialized. A failed installation requires
recreating the engine. Changing precision also requires a fresh engine.

## Source checks

The focused source checks need Python standard-library modules only:

```bash
python -m unittest discover -s examples/pi05/orin_int8 -p test_source.py -v
```

They cover lazy imports, package paths, fallback dispatch, rejection of
changed source files, rejection before touching an engine, and build-option
validation. They do not establish current-main runtime compatibility.

## Standalone native operators

The native operators can be reviewed and compiled independently of the model
adapter. Compilation requires an SM87 CUDA toolchain, the Python environment
for that toolchain, CUTLASS 4.4.2 headers, and installed FlashInfer headers.
Build paths and job count are explicit arguments; this example adds no
`PHYAI_*` environment variables.

```bash
PYTHONPATH=examples/pi05/orin_int8 python -m phyai_orin_int8 --build \
  --cutlass-include /path/to/cutlass/include --build-jobs 1
python examples/pi05/orin_int8/test_gpu_ops.py \
  --cutlass-include /path/to/cutlass/include
```

Use `--cache-dir` to choose a writable build cache. Otherwise it defaults to
`~/.cache/phyai/orin_int8`. The cache identity includes source, compiler flags,
Python/PyTorch ABI and required headers. Build options cannot change after a
native module has been loaded. Importing the package does not build or
initialize CUDA.

The GPU checks compare quantization codes and scales against CPU float32,
INT8 GEMM against CPU INT64, and CUDA Graph A/B/A input updates. They must be
rerun on any newly proposed toolchain. Historical passes do not qualify a
new PyTorch, CUDA or FlashInfer version.

## Retained deployment reference

`run.py` and `phyai_orin_int8/runtime.py` preserve the deployment integration
as review material. Their legacy model/configuration assumptions are still
behind the source gate. They are not a current-main demo.

In a qualified source snapshot, configure explicit build paths before
installing on a fresh BF16 engine:

```python
import torch
from phyai_orin_int8 import configure, install

configure(cutlass_include="/path/to/cutlass/include", build_jobs=1)
with torch.inference_mode():
    handle = install(engine, [request_m528, request_m560])
```

`VALIDATION.md` and `MIGRATION_VALIDATION.json` describe historical deployment
and migration evidence, including 91/100 LIBERO-10 against BF16 94/100 and
150 Graph plus 150 eager migration outputs matching the retained version.
Those results do not describe a new run on this branch. No accuracy threshold
is changed.

## Before marking the PR ready

Port the scheduler, engine configuration and graph hooks; audit the RoPE
contract and protected precision; then run source/pre-commit checks, native
GPU references, fixed-input Graph/eager/fallback regressions and matched
benchmarks on the target checkout. Report the exact source and toolchain.
Keep the PR in draft while those current-main results are absent.
