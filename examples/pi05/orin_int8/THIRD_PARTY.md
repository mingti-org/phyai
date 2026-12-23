# Third-party implementation attribution

- `phyai_orin_int8/**` CUDA Tensor Core GEMM code is a PhyAI integration and
  shape specialization built from NVIDIA CUTLASS components. Public headers
  are supplied through the explicit `--cutlass-include` argument; they are not vendored here.
  The validated header set was CUTLASS 4.4.2. Its BSD-3-Clause notice is in
  `phyai_orin_int8/licenses/CUTLASS.txt`.
- `phyai_orin_int8/producers/weight_quant.cu` extracts only the generic rowwise
  maximum/INT8 quantization math from the public Hugging Face repository
  `flashrt/int8-transformer-primitives`, revision
  `08233900977dac3ecb0559b7f54b0fa71213a34e`, file
  `int8-transformer-primitives/csrc/int8_transformer_primitives.cu`.
  The source carries `SPDX-License-Identifier: Apache-2.0`; the snapshot's root
  license is MIT, copyright 2026 Liang Su. Both the source SPDX notice and
  supplied license texts are retained in `phyai_orin_int8/licenses/`.
  Changes: retain the original max/round/scale/code functions, add tensor
  argument checks and use the caller's current CUDA stream. No third-party
  GEMM implementation is copied from that library.
- `phyai_orin_int8/dataflow/rope_kv/rope_kv.cu` uses the installed FlashInfer
  cached NeoX RoPE helper (`flashinfer/pos_enc.cuh`) to preserve arithmetic.
  FlashInfer and its headers remain explicit environment dependencies.
- Per-layer adapters and project-specific CUDA/Triton kernels originate in
  the retained PhyAI experiments. They retain the same formulas, BF16
  rounding boundaries, INT8 range and graph-buffer ownership. The source
  migration manifest is distributed with the PR preparation package.

This example does not require the FlashRT framework, its weights, its graph
runtime or any of its precompiled shared libraries.
