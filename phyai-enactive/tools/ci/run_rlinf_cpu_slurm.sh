#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 <candidate-commit> [base-commit]" >&2
    exit 2
fi
repo=$(git rev-parse --show-toplevel)
objects=$(git rev-parse --path-format=absolute --git-path objects)
candidate=$(git rev-parse --verify --end-of-options "$1^{commit}")
base=$(git rev-parse --verify --end-of-options "${2:-refs/heads/master}^{commit}")
pin=$(git rev-parse "$candidate:third_party/RLinf")
# Git hooks export repository-local variables. The test checkout has its own index and refs.
mapfile -t git_environment < <(git rev-parse --local-env-vars)
unset "${git_environment[@]}"

cd "$repo"
mkdir -p outputs/tmp
run=$(mktemp -d "$repo/outputs/tmp/rlinf-master.XXXXXXXX")
checkout="$run/checkout"
report="$run/rlinf-contracts.xml"
printf 'Checking candidate %s against master %s. Logs: %s\n' "$candidate" "$base" "$run"

# The committed base defines which tests and skip policy the candidate must pass.
git show "$base:tools/ci/run_rlinf_cpu.sh" > "$run/run.sh"
git init --quiet "$checkout"
printf '%s\n' "$objects" > "$checkout/.git/objects/info/alternates"
git -C "$checkout" checkout --quiet --detach "$candidate"
if [[ -e third_party/RLinf/.git ]] && git -C third_party/RLinf cat-file -e "$pin^{commit}"; then
    git clone --quiet --shared --no-checkout "$repo/third_party/RLinf" "$checkout/third_party/RLinf"
    git -C "$checkout/third_party/RLinf" checkout --quiet --detach "$pin"
else
    git -C "$checkout" submodule update --init --depth 1 -- third_party/RLinf
fi

# The candidate has its own source tree and uses the integration repository's only venv.
# Child processes and CLI entry points resolve the same environment through this link.
test -x "$repo/.venv/bin/python"
ln -sT "$repo/.venv" "$checkout/.venv"
trap 'if [[ -L "$checkout/.venv" ]]; then unlink "$checkout/.venv"; fi' EXIT
export VIRTUAL_ENV="$repo/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"

# The local installation selects the Slurm account, partition, QoS and node.
slurm_options=$(git config --local --get enactive.rlinfSlurmOptions || true)
read -r -a slurm_options <<< "$slurm_options"
sbatch --wait --parsable "${slurm_options[@]}" \
    --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=00:15:00 --gres=none \
    --job-name=enactive-rlinf-cpu --chdir="$checkout" --output="$run/slurm-%j.log" \
    "$run/run.sh" "$report" "$candidate" | tee "$run/job-id"
test -s "$report"
rm -rf -- "$checkout"
printf 'RLinf CPU passed for %s. JUnit: %s\n' "$candidate" "$report"
