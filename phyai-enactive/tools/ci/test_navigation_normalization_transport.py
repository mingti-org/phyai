"""CPU checks at client/worker/merged-result boundaries, without simulators."""

import ast
import hashlib
import json
from types import SimpleNamespace
from typing import Optional

import pytest
import torch

from enactive.core.common.navigation_normalization import NavigationNormalization, select_normalization
from tools.ci.habitat_test_support import HABITAT_HTTP_CLIENT, habitat_client_method
from tools.ci.test_task_navigation_normalization import pair


def provenance(task="tracking"):
    return select_normalization(NavigationNormalization((("vln", pair()),)), task).to_dict()


@pytest.mark.parametrize("backend", ["habitat", "evtbench", "insight"])
def test_eval_flags_reach_each_server_worker(backend, tmp_path):
    from enactive.evaluation.online import habitat_pool, evtbench_pool, insight
    module = {"habitat": habitat_pool, "evtbench": evtbench_pool, "insight": insight}[backend]
    argv = [
        "checkpoint", "--repo", str(tmp_path), "--prompt", "prompt.py", "--output", str(tmp_path),
        "--gpus", "0", "--normalization-task", "vln", "--normalization-path", "/explicit/stats.json",
    ]
    if backend == "evtbench":
        argv += ["--suite", "stt", "--evtbench-root", str(tmp_path), "--evtbench-python", "python"]
    if backend == "insight":
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--repo")
        insight.add_pool_args(parser)
        argv += ["--insight-python", "python", "--insight-config", "fixture.yaml"]
    else:
        parser = module.build_parser()
    args = parser.parse_args(argv)
    spec = SimpleNamespace(gpu=0, port=10000, output_dir=tmp_path, session_capacity=2)
    env = module.server_environment(args, spec)
    assert env["ENACTIVE_SIM_NORMALIZATION_TASK"] == "vln"
    assert env["ENACTIVE_SIM_NORMALIZATION_PATH"] == "/explicit/stats.json"


@pytest.mark.skipif(not HABITAT_HTTP_CLIENT.is_file(), reason="Habitat checkout is not available")
def test_habitat_payload_and_response_keep_task_and_provenance():
    tree = ast.parse(HABITAT_HTTP_CLIENT.read_text(encoding="utf-8"))
    method = habitat_client_method(tree, "_protocol_observation")
    response = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_action_response")
    keys = next(node for node in tree.body if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == "_RESPONSE_METADATA_KEYS" for target in node.targets))
    scope = {"Optional": Optional, "hashlib": hashlib}
    exec(compile(ast.Module(body=[keys, method, response], type_ignores=[]), str(HABITAT_HTTP_CLIENT), "exec"), scope)
    client = SimpleNamespace(_active_identity=("assignment", "env", "episode"), _next_request_sequence=0, navigation_task="vln")
    payload = scope["_protocol_observation"](client, {})
    assert payload["navigation_task"] == "vln"
    normal = provenance("vln")
    assert scope["_action_response"]({"normalization": normal}, [0], 0)["normalization"] == normal


def test_request_tasks_stay_isolated_and_invalid_reset_preserves_live_session(tmp_path):
    import asyncio
    from fastapi import HTTPException
    from enactive.runtime.inference.navigation.normalization import NavigationNormalizers
    from tools.ci.test_navigation_handler_ownership import _handler, Request

    table_path = tmp_path / "normalization.json"
    table_path.write_text(json.dumps(NavigationNormalization((("vln", pair()),)).to_dict()))

    async def exercise():
        handler = _handler(tmp_path)
        handler.task_normalizers = NavigationNormalizers(tmp_path, normalization_path=table_path)
        seen = {}

        async def infer(runtime, request):
            seen[runtime.identity[-1]] = runtime
            runtime.episode_state.act_call_index += 1
            runtime.episode_state.last_summary = "preserve this history"
            selection = request.state.normalizer.selection
            return {"calls": runtime.episode_state.act_call_index, "normalization": selection.to_dict()}

        handler._act_impl = infer

        def request(episode, task, request_id="first", sequence=0, reset=None):
            return Request({"observation": dict(
                assignment_id="run", env_id=episode, episode_id=episode,
                request_id=request_id, request_sequence=sequence, reset=reset, navigation_task=task,
            )})

        vln = await handler.act(request("one", "vln"))
        tracking = await handler.act(request("two", "tracking"))
        assert vln["normalization"]["navigation_task"] == "vln"
        assert tracking["normalization"]["navigation_task"] == "tracking"
        assert vln["normalization"]["normalization_task"] == tracking["normalization"]["normalization_task"] == "vln"
        runtime = seen["one"]
        assert runtime.next_request_sequence == 1
        for invalid in (None, "unknown"):
            with pytest.raises(HTTPException) as error:
                await handler.act(request("one", invalid, request_id="invalid-reset", reset=True))
            assert error.value.status_code == 422
            assert runtime.next_request_sequence == 1
            assert runtime.episode_state.act_call_index == 1
            assert runtime.episode_state.last_summary == "preserve this history"
            assert "first" in runtime.request_cache
        resumed = await handler.act(request("one", "vln", request_id="second", sequence=1))
        assert resumed["calls"] == 2
        assert seen["two"].episode_state.act_call_index == 1
        await handler.session_registry.close()

    asyncio.run(exercise())


def test_debug_history_tokens_use_the_selected_task_bounds():
    from enactive.runtime.inference.navigation.action_history_tokens import format_hist_token_debug

    lower, upper = torch.zeros(4), torch.ones(4)
    calls = []
    def token_ids(actions, *, history_action_bounds):
        calls.append((actions, history_action_bounds))
        return [[12, 34]]
    model = SimpleNamespace(_history_action_token_ids=token_ids)
    tokenizer = SimpleNamespace(convert_ids_to_tokens=lambda ids: [f"token-{value}" for value in ids])
    actions = torch.ones(1, 16, 4)
    rendered = format_hist_token_debug(model, tokenizer, actions, history_action_bounds=(lower, upper))
    assert rendered == "num_tokens: 2\ntoken_ids: 12 34\ntoken_names: token-12 token-34"
    assert calls[0][0] is actions
    assert calls[0][1][0] is lower and calls[0][1][1] is upper


def test_client_stop_and_two_shard_merges_keep_provenance(tmp_path):
    from enactive.runtime.client.deploy import _run_one_episode
    from enactive.runtime.simulator.base import EpisodeSpec
    from enactive.evaluation.online.evtbench_results import merge_evtbench_results
    from enactive.evaluation.online.habitat_results import merge_habitat_results
    from tools.ci.test_realworld_deploy_lifecycle import _Backend
    from tools.ci.test_evtbench_pool import _result_row
    normal = provenance()
    result = _run_one_episode(
        _Backend(), SimpleNamespace(act=lambda _: {"actions": [], "stop": True, "replan_rounds": 0, "normalization": normal}),
        tmp_path / "client", spec=EpisodeSpec("live-1", "follow", "scene-1"),
        episode_index=0, max_act_calls=1, save_snapshots=False,
    )
    assert result["normalization"] == normal
    paths = []
    for index in range(2):
        path = tmp_path / f"evt{index}.jsonl"
        row = _result_row(index, scene_id="scene", official_episode_id=str(index), success=True,
                          following_step=2, total_step=3, collision=0.)
        path.write_text(json.dumps({**row, "normalization": normal}) + "\n")
        paths.append(path)
    rows, summary = merge_evtbench_results(paths, tmp_path / "evt", evtbench_root=tmp_path, suite="stt", expected_indices=[0, 1])
    assert all(row["normalization"] == normal for row in rows)
    assert summary["normalization_usage"] == [{**normal, "episode_count": 2}]
    habitat = provenance("vln")
    for index, path in enumerate(paths):
        path.write_text(json.dumps({"scene_id": "scene", "episode_id": str(index), "success": 1., "spl": 1.,
                                   "os": 1., "ne": .1, "min_distance": .1, "path_length": 1., "shortest_path_length": 1.,
                                   "stopped": True, "success_distance": 1., "termination_kind": "model_stop",
                                   "normalization": habitat}) + "\n")
    rows = merge_habitat_results(paths, tmp_path / "habitat", native_success_distance_m=1.)
    summary = json.loads((tmp_path / "habitat/summary.json").read_text())
    assert all(row["normalization"] == habitat for row in rows)
    assert summary["normalization_usage"] == [{**habitat, "episode_count": 2}]
