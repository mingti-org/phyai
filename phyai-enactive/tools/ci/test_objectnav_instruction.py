"""CPU-only ObjectNav language contract; native category identities stay unchanged."""

import pytest

from enactive.runtime.simulator.objectnav_instruction import objectnav_instruction


@pytest.mark.parametrize(
    "benchmark,category,expected",
    [
        ("hm3d", "plant", "Find a plant."),
        ("hm3d", "tv_monitor", "Find a TV monitor."),
        ("hm3d", "chair", "Find a chair."),
        ("hm3d", "sofa", "Find a sofa."),
        ("ovon", "plant", "Find a plant."),
        ("ovon", "tv", "Find a tv."),
        ("ovon", "tv stand", "Find a tv stand."),
        ("ovon", "sofa", "Find a sofa."),
        ("ovon", "refrigerator", "Find a refrigerator."),
        ("ovon", "kitchen lower cabinet", "Find a kitchen lower cabinet."),
        ("ovon", "office_chair", "Find a office chair."),
        ("ovon", "  office__chair  ", "Find a office chair."),
    ],
)
def test_objectnav_instruction(benchmark, category, expected):
    assert objectnav_instruction(category, benchmark=benchmark) == expected


@pytest.mark.parametrize("category", ["", "   ", "___"])
def test_empty_category_is_not_a_navigation_goal(category):
    with pytest.raises(ValueError, match="non-empty category"):
        objectnav_instruction(category, benchmark="ovon")


def test_unknown_benchmark_is_rejected():
    with pytest.raises(ValueError, match="unsupported ObjectNav benchmark"):
        objectnav_instruction("chair", benchmark="unknown")
