"""Singleton histogram updates must preserve the original NumPy statistics."""

import numpy as np
import pytest

from enactive.data.trajectory.sharded.stats import RunningStats


class HistogramReference(RunningStats):
    def _update_histograms(self, batch):
        flat = batch.reshape(batch.shape[0], -1)
        for i in range(flat.shape[1]):
            hist, _ = np.histogram(flat[:, i], bins=self._flat_bin_edges[i])
            self._flat_histograms[i] += hist


@pytest.mark.parametrize("num_bins", [4, 5000])
def test_singleton_and_mixed_updates_preserve_full_state(num_bins):
    rng = np.random.default_rng(42)
    actual = RunningStats(num_bins)
    reference = HistogramReference(num_bins)
    batches = [np.zeros((1, 4)) for _ in range(10)]
    batches += [
        rng.normal(size=(7 if i % 9 == 0 else 1, 4)) * (i + 1)
        for i in range(80)
    ]
    batches += [np.array([[0., 15., -15., 180.]]) * (-1) ** i for i in range(20)]
    for batch in batches:
        actual.update(batch)
        reference.update(batch)
        assert actual.state_dict() == reference.state_dict()
    for key, value in reference.get_statistics().items():
        np.testing.assert_array_equal(actual.get_statistics()[key], value)


@pytest.mark.parametrize("edges", [
    [-2., -1., 0., 1., 2.],
    [-2., 0., 0., 1., 2.],
    [-2., 0., 1., 2., 2.],
    [1., 1., 1., 1., 1.],
])
def test_singleton_bin_boundaries_match_numpy(edges):
    edges = np.array(edges)
    stats = RunningStats(len(edges) - 1)
    stats._flat_bin_edges = edges[None]
    values = np.concatenate([
        edges, np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf),
        [np.nan, -np.inf, np.inf],
    ])
    for value in values:
        stats._flat_histograms = np.zeros((1, len(edges) - 1))
        stats._update_histograms(np.array([[value]]))
        expected, _ = np.histogram([value], bins=edges)
        np.testing.assert_array_equal(stats._flat_histograms[0], expected)
