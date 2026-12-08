#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 <candidate-commit> [base-commit]" >&2
    exit 2
fi
repo="$(git rev-parse --show-toplevel)/phyai-enactive"
objects=$(git rev-parse --path-format=absolute --git-path objects)
candidate=$(git rev-parse --verify --end-of-options "$1^{commit}")
base=$(git rev-parse --verify --end-of-options "${2:-refs/heads/master}^{commit}")
# Git hooks export repository-local variables. The test checkout has its own index and refs.
while IFS= read -r variable; do
    unset "$variable"
done < <(git rev-parse --local-env-vars)

cd "$repo"
mkdir -p outputs/tmp
run=$(mktemp -d "$repo/outputs/tmp/rlinf-master.XXXXXXXX")
worktree="$run/checkout"
checkout="$worktree/phyai-enactive"
report="$run/rlinf-contracts.xml"
printf 'Checking candidate %s against master %s. Logs: %s\n' "$candidate" "$base" "$run"

# The committed base defines which tests and skip policy the candidate must pass.
git show "$base:phyai-enactive/tools/ci/run_rlinf_cpu.sh" > "$run/run.sh"
git init --quiet "$worktree"
printf '%s\n' "$objects" > "$worktree/.git/objects/info/alternates"
git -C "$worktree" checkout --quiet --detach "$candidate"
pin=$("$repo/.venv/bin/python" "$checkout/scripts/fetch_deps.py" --print-commit rlinf)
if [[ -e third_party/RLinf/.git ]] && git -C third_party/RLinf cat-file -e "$pin^{commit}"; then
    git clone --quiet --shared --no-checkout "$repo/third_party/RLinf" "$checkout/third_party/RLinf"
    git -C "$checkout/third_party/RLinf" checkout --quiet --detach "$pin"
else
    "$repo/.venv/bin/python" "$checkout/scripts/fetch_deps.py" rlinf
fi

# The candidate has its own source tree and uses the integration repository's only venv.
# Child processes and CLI entry points resolve the same environment through this link.
test -x "$repo/.venv/bin/python"
test ! -e "$checkout/.venv"
ln -s "$repo/.venv" "$checkout/.venv"
trap 'if [[ -L "$checkout/.venv" ]]; then unlink "$checkout/.venv"; fi' EXIT
export VIRTUAL_ENV="$repo/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"

# The local installation selects the Slurm account, partition, QoS and node.
slurm_options=$(git config --local --get enactive.rlinfSlurmOptions || true)
sbatch_args=(--wait --parsable)
if [[ -n "$slurm_options" ]]; then
    read -r -a extra_options <<< "$slurm_options"
    sbatch_args+=("${extra_options[@]}")
fi
sbatch "${sbatch_args[@]}" \
    --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=00:15:00 --gres=none \
    --job-name=enactive-rlinf-cpu --chdir="$checkout" --output="$run/slurm-%j.log" \
    "$run/run.sh" "$report" "$candidate" | tee "$run/job-id"
test -s "$report"
rm -rf -- "$worktree"
printf 'RLinf CPU passed for %s. JUnit: %s\n' "$candidate" "$report"
