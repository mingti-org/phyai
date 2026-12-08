"""Explicit history slot coordinates remain independent of frame sampling gaps."""
import torch

from enactive.modeling.components.visual_memory.temporal_vit import TemporalVitConfig, fixed_temporal_pos


def test_slot_positions_preserve_reference_even_with_irregular_frame_gaps():
    gaps = torch.tensor([-250.0, -194.0, -83.5, 0.0])
    kwargs = dict(num_frames=4, dim=12, device='cpu', dtype=torch.float32)
    slots = fixed_temporal_pos(**kwargs, mode='fixed_sinusoidal_slot_zero_current', frame_gaps=gaps)
    reference = fixed_temporal_pos(**kwargs)
    elapsed = fixed_temporal_pos(**kwargs, frame_gaps=gaps)
    torch.testing.assert_close(slots, reference, rtol=0, atol=0)
    assert not torch.equal(slots[:-1], elapsed[:-1])
    torch.testing.assert_close(slots[-1], torch.zeros(12), rtol=0, atol=0)
    TemporalVitConfig(temporal_pos_embed='fixed_sinusoidal_slot_zero_current')


def test_single_slot_is_zero_independent_of_supplied_gap():
    result = fixed_temporal_pos(num_frames=1, dim=7, device='cpu', dtype=torch.bfloat16,
                               mode='fixed_sinusoidal_slot_zero_current', frame_gaps=torch.tensor([-42.0]))
    torch.testing.assert_close(result, torch.zeros((1,7),dtype=torch.bfloat16), rtol=0, atol=0)
