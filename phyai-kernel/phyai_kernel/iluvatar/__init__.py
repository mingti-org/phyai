"""Iluvatar CoreX kernels: ixinfer FMHA, native CUDA norm/RoPE/activation/GDN, and ixmm MoE.

Importing this package does not load ``libcuinfer`` or ``ixmm``. That happens
when an adapter module is called, or when :func:`availability.available` probes
the machine.
"""
