#!/usr/bin/env bash
set -euo pipefail

if (( $# > 2 )); then
    echo "Usage: $0 [junit-report] [expected-commit]" >&2
    exit 2
fi
report=${1:-rlinf-contracts.xml}
commit=$(git rev-parse HEAD)
if [[ $# == 2 && "$commit" != "$2" ]]; then
    echo "Expected candidate $2, found $commit." >&2
    exit 1
fi
pin=$(git rev-parse "$commit:third_party/RLinf")
if [[ $(git -C third_party/RLinf rev-parse HEAD) != "$pin" ]]; then
    echo "The RLinf checkout must match the candidate's gitlink $pin." >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES= NO_ALBUMENTATIONS_UPDATE=1
export PYTHONPATH="$PWD/third_party/RLinf${PYTHONPATH:+:$PYTHONPATH}"
python=.venv/bin/python
printf 'RLinf CPU candidate %s on %s, RLinf pin %s.\n' "$commit" "$(hostname -s)" "$pin"

printf 'Require the actual pinned worker API\n'
"$python" - <<'PYTHON'
from pathlib import Path
import sys

import rlinf
import torch
from enactive.training.rl.rlinf.runtime import EnactiveOnPolicyActor, EnactiveChunkedEnvWorker, EnactiveRolloutWorker
from enactive.training.rl.rlinf.rlt_workers import EnactiveRLTActorWorker
from rlinf.data.schema.embodied_trajectory_builder import EmbodiedTrajectoryBuilder
from transformers import Trainer

print(f"RLT Python environment: {Path(sys.prefix).resolve()}, PyTorch {torch.__version__}, CUDA build {torch.version.cuda}")
assert Path(rlinf.__file__).resolve().is_relative_to(Path("third_party/RLinf").resolve())
PYTHON

printf 'Check the saved RLinf RLT Stage 1 and Stage 2 golden\n'
"$python" -m tools.ci.rlt_golden check

printf 'Execute RL contracts and verify the JUnit skip policy\n'
"$python" -m pytest -q tools/ci/test_rlinf_upgrade.py \
    tools/ci/test_rlt_*.py tools/ci/test_arx_rlt_*.py tools/ci/test_cobot_rl_protocol.py \
    --junitxml="$report"
"$python" - "$report" <<'PY'
import os
import sys
import xml.etree.ElementTree as E

suites = E.parse(sys.argv[1]).getroot().findall("testsuite")
assert suites and sum(int(s.attrib.get("tests", 0)) for s in suites) > 0
oracle_missing = not os.environ.get("RLINF_REFERENCE_ROOT")
native_dtype_tests = {
    "test_effective_values_match_actual_native_owner_for_every_mapped_category",
    "test_other_state_and_value_parameters_are_not_bf16_rounded",
}
allowed, unexpected = [], []
for suite in suites:
    for case in suite.findall("testcase"):
        skip = case.find("skipped")
        if skip is None:
            continue
        classname = case.get("classname", "")
        name = case.get("name", "")
        reason = skip.get("message", "")
        item = f"{classname}::{name}"
        if (
            oracle_missing
            and classname == "tools.ci.test_rlt_weight_load_semantics"
            and name.split("[", 1)[0] in native_dtype_tests
            and reason == "Set RLINF_REFERENCE_ROOT for the actual pinned original dtype owner"
        ):
            allowed.append(item)
        else:
            unexpected.append(f"{item}: {reason}")
assert not unexpected, f"Unexpected RLinf contract skips: {unexpected}"
if allowed:
    print("::notice::RLINF_REFERENCE_ROOT is not configured; external native-oracle tests were skipped:")
    print("\n".join(f"  - {item}" for item in allowed))
PY

test "$(git rev-parse HEAD)" = "$commit"
