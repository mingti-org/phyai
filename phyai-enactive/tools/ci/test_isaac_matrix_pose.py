"""Raw Isaac matrices enter the current continuous navigation pipeline."""
from __future__ import annotations

import copy
import json
from contextlib import closing
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.spatial.transform import Rotation

from enactive.core.common.decoded_images import materialize_decoded_images
from enactive.core.common.navigation_normalization import NavigationNormalization
from enactive.data.adapters import get_dataset_adapter
from enactive.data.trajectory.sharded.data_types.isaac_matrix_pose import canonical_matrix_poses
from enactive.data.trajectory.sharded.episode_loader import LeRobotEpisodeLoader
from enactive.data.trajectory.sharded.factory import DatasetConfig, _resolve_dataset_type_config
from enactive.data.trajectory.sharded.transforms.pose import TrajectoryRepresentationTransform, PoseConversionTransform
from enactive.data.trajectory.sharded.navigation_stats import prepare_task_statistics
from enactive.data.vla import with_resolved_navigation_config
from enactive.training.sft.navigation_normalization import resolve_training_normalization
from tools.ci.test_task_navigation_normalization import pair
from tools.ci.test_task_navigation_pipeline import build


def matrix(xyz=(0, 0, 0), yaw=0, pitch=0, roll=0):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler('ZYX', [yaw, pitch, roll], degrees=True).as_matrix()
    out[:3, 3] = xyz
    return out


@pytest.mark.parametrize('yaw', [0, 90, -90, 180, 179])
@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize('sign', [-1, 1])
def test_heading_body_axes_and_wrapped_yaw_use_shared_geometry(yaw, axis, sign):
    body_delta = np.eye(3)[axis] * sign
    world_delta = Rotation.from_euler('z', yaw, degrees=True).apply(body_delta)
    poses = canonical_matrix_poses(np.stack([matrix(yaw=yaw), matrix(world_delta, yaw=yaw + 3)]))
    poses = PoseConversionTransform(['action'])({'action': poses})
    actions = TrajectoryRepresentationTransform('action', repr='xyz_yaw_deg', trajectory_representation='step_delta')(poses)['action']
    np.testing.assert_allclose(actions[0], [*body_delta, 3], atol=2e-5)


def test_chunk_anchor_future_keeps_history_and_statistics_as_step_deltas():
    poses = np.array([[0, 0, 0, 0], [1, 0, 0, 90], [1, 2, 0, 180]], dtype=np.float32)
    metadata = {"trajectory_representation": "chunk_anchor"}
    future = TrajectoryRepresentationTransform("action", repr="xyz_yaw_deg")
    history = TrajectoryRepresentationTransform(
        "action", repr="xyz_yaw_deg", trajectory_representation="step_delta",
    )
    for transform in (future, history):
        transform.set_metadata(metadata)
    np.testing.assert_array_equal(future({"action": poses.copy()})["action"], poses[1:])
    np.testing.assert_allclose(
        history({"action": poses.copy()})["action"], [[1, 0, 0, 90], [2, 0, 0, 90]], atol=1e-6,
    )


def test_tilt_is_projected_before_navigation_translation_and_raw_matrices_are_unchanged():
    raw = np.stack([matrix(yaw=90, pitch=30, roll=15), matrix((0, 1, 1), yaw=90, pitch=40, roll=20)])
    before = raw.copy()
    poses = canonical_matrix_poses(raw)
    from enactive.data.trajectory.sharded.transforms.pose import RelativePoseTransform
    result = RelativePoseTransform('action', 'state', ref_index=0)({'action': poses, 'state': poses[:1]})
    result = PoseConversionTransform(['action'])(result)
    np.testing.assert_allclose(result['action'][1], [1, 0, 1, 0], atol=2e-5)
    np.testing.assert_array_equal(raw, before)


@pytest.mark.parametrize('bad', ['shape', 'nan', 'bottom', 'scale', 'reflection', 'vertical'])
def test_invalid_raw_transform_fails_at_the_adapter(bad):
    value = matrix()[None]
    if bad == 'shape':
        value = value[:, :3]
    elif bad == 'nan':
        value[0, 0, 3] = np.nan
    elif bad == 'bottom':
        value[0, 3, 0] = 1
    elif bad == 'scale':
        value[0, 0, 0] = 2
    elif bad == 'reflection':
        value[0, 0, 0] = -1
    else:
        value = matrix(pitch=90)[None]
    with pytest.raises(ValueError, match='Isaac'):
        canonical_matrix_poses(value)


def write_source(root: Path, *, count=4):
    meta = root / 'meta'
    meta.mkdir(parents=True)
    views = ('front', 'left', 'right', 'rear')
    info = {
        'codebase_version': 'v2.1', 'robot_type': 'drone', 'total_episodes': 1,
        'total_frames': count, 'fps': 10, 'chunks_size': 1000,
        'data_path': 'episode_{episode_index}.parquet', 'video_path': '{video_key}.mp4',
        'features': {'action': {'dtype': 'float32', 'shape': [4, 4]},
                     **{f'video.{view}': {'dtype': 'video', 'shape': [48, 64, 3]} for view in views}},
    }
    (meta / 'info.json').write_text(json.dumps(info))
    (meta / 'episodes.jsonl').write_text(json.dumps({'episode_index': 0, 'length': count}) + '\n')
    (meta / 'tasks.jsonl').write_text(json.dumps({'task_index': 0, 'task': {'task': 'Follow the target'}}) + '\n')
    pd.DataFrame({
        'action': [matrix((0, step * .2, step * .1), yaw=90).tolist() for step in range(count)],
        'observation.camera.0.intrinsic': [np.eye(3).tolist()] * count,
        'observation.camera.0.extrinsic': [np.eye(4).tolist()] * count,
        'task_index': [0] * count,
    }).to_parquet(root / 'episode_0.parquet')
    colors = np.array([[240, 20, 20], [20, 240, 20], [20, 20, 240], [220, 220, 220]], dtype=np.uint8)
    for view, color in zip(views, colors):
        with av.open(str(root / f'video.{view}.mp4'), mode='w') as output:
            stream = output.add_stream('libx264', rate=10)
            stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
            stream.options = {'crf': '0', 'preset': 'ultrafast'}
            for _ in range(count):
                frame = av.VideoFrame.from_ndarray(np.broadcast_to(color, (48, 64, 3)).copy(), format='rgb24')
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
    return {'adapter': 'isaac_matrix_pose', 'navigation_task': 'tracking', 'path': str(root)}, colors


def metadata():
    return {
        'action_horizon': 16, 'valid_action_dim': 4, 'understander_memory_size': 2,
        'understander_multiview': {
            'enabled': True, 'view_keys': {v: f'video.{v}' for v in ('front', 'left', 'right', 'rear')},
            'view_order': ['front', 'left', 'right', 'rear'], 'missing_view_strategy': 'error',
        },
    }


def test_sharded_open_loop_data_uses_raw_colors_without_augmentation_rng(tmp_path, monkeypatch):
    source, _ = write_source(tmp_path / "raw")
    config = {
        "action_horizon": 16,
        "traj_align_length_m": -1,
        "shuffle": False,
        "datasets": [source],
        "understander_image_resolution": [8, 8],
        "understander_multiview": metadata()["understander_multiview"],
    }
    table = NavigationNormalization((("tracking", pair()),))
    config = with_resolved_navigation_config(config, table=table.to_dict(), sources={})
    result = build(config, tmp_path, eval_mode=True)

    loader = LeRobotEpisodeLoader(source["path"])
    with loader.load_episode(0) as episode:
        source_colors = torch.from_numpy(np.stack([
            episode.frames(f"video.{view}", [0])[0, 0, 0]
            for view in ("front", "left", "right", "rear")
        ])).float()

    default_rng = np.random.default_rng

    def require_seed(seed=None):
        assert seed is not None, "sharded evaluation must not sample visual augmentation"
        return default_rng(seed)

    monkeypatch.setattr(np.random, "default_rng", require_seed)
    with closing(iter(result.train_dataset)) as samples:
        sample = materialize_decoded_images(next(samples), device="cpu")

    torch.testing.assert_close(sample["understander_current_view_images"][0, :, :, 0, 0], source_colors, atol=2, rtol=0)
    torch.testing.assert_close(sample["understander_images"][0, -1, :, 0, 0], source_colors[0], atol=2, rtol=0)
    torch.testing.assert_close(sample["generator_images"][0, -1, :, 0, 0], source_colors[0], atol=2, rtol=0)


@pytest.mark.parametrize('count', [1, 4])
def test_actual_parquet_video_extraction_stats_collation_and_optimizer_step(tmp_path, count):
    source, colors = write_source(tmp_path / 'raw', count=count)
    raw_path = Path(source['path']) / 'episode_0.parquet'
    original = raw_path.read_bytes()
    spec = get_dataset_adapter(source['adapter'])
    assert spec.builder == 'canonical_sharded' and spec.action_dim == 4
    cfg = DatasetConfig(path=source['path'], adapter=spec.name, dataset_type=spec.implementation_key)
    data_type = _resolve_dataset_type_config(cfg, metadata())
    loader = LeRobotEpisodeLoader(source['path'])
    with loader.load_episode(0) as episode:
        raw_intrinsics = episode.frames('observation.camera.0.intrinsic', [0])
        np.testing.assert_array_equal(raw_intrinsics, np.eye(3)[None])
        extracted = data_type.train_extractor(episode, 0)
        assert extracted['instruction'] == ['Follow the target']
        from enactive.data.common.understander_multiview import understander_current_view_field_name
        current = [extracted[understander_current_view_field_name(view)][0].mean(axis=(0, 1))
                   for view in ('front', 'left', 'right', 'rear')]
        np.testing.assert_allclose(current, colors, atol=3)
        target = data_type.stats_extractor(episode, 0)
        for transform in data_type.stats_transforms:
            target = transform(target)
        expected = np.zeros((16, 4), np.float32)
        expected[:count - 1] = [.2, 0, .1, 0]
        np.testing.assert_allclose(target['action'], expected, atol=1e-6)
    config = {'action_horizon': 16, 'traj_align_length_m': -1, 'shuffle': False,
              'datasets': [source], 'understander_multiview': metadata()['understander_multiview']}
    if count == 1:
        # A singleton episode can use declared statistics; it cannot estimate variance.
        stats_path = tmp_path / 'declared_stats.json'
        stats_path.write_text(json.dumps(NavigationNormalization((('tracking', pair()),)).to_dict()))
        config['navigation_normalization'] = {'stats_paths': {'tracking': str(stats_path)}}
    table, sources = resolve_training_normalization(config, checkpoint=None, prepare=lambda task: prepare_task_statistics(
        config, task, cache_dir=tmp_path / 'cache', workers=1,
    ))
    result = build(with_resolved_navigation_config(config, table=table.to_dict(), sources=sources), tmp_path)
    samples = list(result.train_dataset)
    assert len(samples) == count
    assert result.checkpoint_norm_stats == table.to_dict()
    from enactive.runtime.inference.navigation.normalization import TaskNormalizer
    from enactive.core.common.navigation_normalization import select_normalization
    normalizer = TaskNormalizer(select_normalization(table, 'tracking'))
    decoded = normalizer.denormalize_action_pred(samples[0]['action_input']['action'][0, :, :4])
    np.testing.assert_allclose(decoded.numpy(), expected, atol=2e-5)
    from enactive.training.sft.vla_collator import VLACoTrainDataCollator
    collator = object.__new__(VLACoTrainDataCollator)
    collator.consume_generator_images = False
    collator.current_view_names = ('front', 'left', 'right', 'rear')
    collator.target_dtype = torch.float32
    collator.enable_geometry_memory = False
    collator.action_targets_enabled = True
    collator.set_navigation_normalization(table.to_dict())
    batch, _ = collator._collate_sample_tensors([samples[0], copy.deepcopy(samples[-1])])
    assert batch['action_input']['action'].shape == (2, 16, 32)
    assert batch['action_input']['navigation_task'] == ['tracking', 'tracking']
    model = torch.nn.Linear(4, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    loss = model(batch['action_input']['state'][:, 0, :4]).square().mean()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert any(not torch.equal(previous, parameter) for previous, parameter in zip(before, model.parameters()))
    assert raw_path.read_bytes() == original
