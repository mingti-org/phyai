# Mapping-Rendering-Reasoning High Policy

This directory contains the `mrr` high-level policy inspired by the System 2
design in the paper:

> SEDualVLN: A Spatially-Enhanced Dual-System for Vision-Language Navigation,
> arXiv:2605.17249.

The paper names this module **System2: Mapping-Rendering-Reasoning MLLM**.  Its
role is different from the lower-level VLN policy: it runs at a lower frequency,
uses explicit map/path evidence, and returns a waypoint or route hint for the
fast action policy to execute.

## Paper Design

SEDualVLN is a dual-system VLN framework.  System 1 is a fast VLM action
generator.  System 2 is a slower high-level planner that uses a general MLLM and
explicit spatial evidence to choose navigation waypoints.

The MRR pipeline has three stages:

1. **Mapping**

   Build an online 3D map and a 2D frontier map from recent visual observations.
   The paper uses LingBot-Map for feed-forward online 3D mapping, then extracts
   frontier points from the 2D map to propose candidate exploration targets.

2. **Rendering**

   For each frontier candidate, compute a collision-free path from the current
   agent location using A*.  Interpolate poses along the path and render virtual
   camera views from the 3D map.  The paper prunes redundant rendered views with
   CLIP-style cosine similarity to reduce MLLM visual tokens.

3. **Reasoning**

   Use an MLLM in two phases.  First, it interprets the top-down 3D map and
   current environment.  Second, it compares rendered path image sequences
   against the natural-language instruction and selects the frontier/path that
   best matches the route.

## Code Layout

- `policy.py`: `MRRHighPolicy`, the concrete `HighPolicy` subclass.
- `lingbot_map.py`: LingBot-Map wrapper for online 3D reconstruction.
- `grid.py`: occupancy/frontier map construction.
- `astar.py`: path search from current pose to frontier candidates.
- `point_render.py`: virtual camera rendering and render pruning utilities.
- `mlm.py`: MLLM provider interface and Codex/heuristic providers.
- `render.py`: debug top-down/candidate visualization.
- `align.py`: coordinate alignment between LingBot output and Enactive/Habitat local
  frames.

## Integration Contract

The parent package `enactive.runtime.inference.navigation.high_policy` owns the shared interface:

- `HighPolicy`
- `HighPolicyInput`
- `HighPolicyOutput`
- `build_high_policy`

MRR is selected with:

```bash
enactive online server output/<run>/checkpoint-XXXXX \
  --high-policy-config scripts/configs/high_policy/navigation__mrr.yaml \
  --port 9998 \
  --cuda 0
```

The output is intentionally lightweight: a selected candidate, an optional local
waypoint, and a route hint.  The lower-level Enactive/VLN policy remains responsible
for producing low-level navigation actions.

## Differences From The Paper Implementation

This implementation follows the paper's MRR structure, but it is adapted to this
repository's simulator/eval stack:

- The high policy lives in `enactive/runtime/inference/navigation/high_policy/` because it is
  part of the shared online navigation runtime, not a second policy architecture.
- It can use real RGB path evidence for debugging when point-cloud rendering is
  unreliable.
- Provider parameters live under the YAML `mrr` section; LingBot parameters live under `mrr.lingbot`.
- `mrr` is the canonical mode name; legacy slow-planner names are not supported.

Reference: https://arxiv.org/html/2605.17249
