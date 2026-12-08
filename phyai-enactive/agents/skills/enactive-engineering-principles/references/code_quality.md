# Code quality

Prefer the existing public interface and the smallest owner-local change. Keep configuration explicit and names source-neutral. Avoid identity-based branches, duplicate wrappers, compatibility re-exports, hidden defaults, and broad exception handling that turns contract errors into warnings.

Validate inputs at the owning parser or protocol boundary and reuse the validated contract downstream. Do not add speculative fallbacks or repeat validation without a separate trust boundary.

Use English for new or changed identifiers, comments, docstrings, and developer-facing errors and logs. Preserve the intended language of user content, prompt recipes, fixtures, and localized documentation.

Annotate new or changed public Python interfaces, registry/runtime hooks, and configuration fields. Document tensor shapes, dtypes, units, and coordinate frames where they define a boundary contract. Follow `pyproject.toml` for Python and lint settings; do not expand a focused change into a repository-wide formatting or annotation sweep.

Review the final diff for dead paths, stale docs, debug output, hard-coded machine paths, nondeterministic tests, and new runtime dependencies. Add a focused contract test for a new registry, parser, checkpoint field, capability, or dependency boundary. Do not add tests that merely mirror a reversible text edit.

## Operator selection contract

Before adding an operator, trace the existing selector from public configuration through
construction, numerical hooks, checkpoint restoration, and execution. Record the owner,
call signature, supported conditions, and affected consumers. Extend that selector and
its owning dispatcher; do not add a projection, precision, activation, or source-specific
flag that secretly chooses another attention implementation.

A fused block receiving hidden states and projection weights must dispatch before QKV
projection. A kernel receiving projected Q/K/V must dispatch after projection. Do not
register one under the other's signature, repeat projection, or create a second policy
or model assembly path to accommodate the implementation.

An explicit backend choice remains authoritative after all configuration hooks. Test
actual calls through the fully assembled model and after save/reload, and assert that
unselected implementations are not called. Cover supported combinations with projection,
training/eval, gradients, masks, autocast, parameter identity, and sharding ownership.
Numerical parity tests supplement this routing contract; they do not replace it.

Keep capability-dependent fallbacks inside the selected backend's documented contract.
Expose requested and executed implementations plus the fallback reason without changing
the saved selector. Reject unsupported combinations before expensive training starts.
When retiring an overloaded option, provide an explicit offline migration that preserves
the old effective arithmetic and leaves original artifacts intact. Keep conversion logic
out of runtime dispatch.

Persisted operator labels must not silently acquire new semantics. Use component schema metadata (not another runtime selector), reject ambiguous older artifacts through every deserialization entry point, and migrate offline. Migration must preserve effective dropout and RNG behavior as well as weights and operator names.
