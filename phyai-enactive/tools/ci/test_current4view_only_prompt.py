"""Current-only media layout does not disable nonvisual history or policy state."""
import pytest

from enactive.core.prompt.layout import build_prompt_turn
from scripts.configs.prompts import cot_10img_current4view as history
from scripts.configs.prompts import cot_current4view_only as current


@pytest.mark.parametrize("inference", [False, True])
def test_current_four_views_exclude_historical_media(inference):
    frames = [object() for _ in range(10)]
    views = [object() for _ in range(4)]
    _, images, videos, content = build_prompt_turn(
        current, instruction="go forward", frames=frames,
        current_view_images=views, current_view_names=current.CURRENT_VIEW_NAMES,
        hist_tokens="PAST_ACTION", summary_context="PAST_SUMMARY",
        sub_mode=3, inference=inference,
    )
    assert current.NUM_UNDERSTANDER_IMAGES == 1
    assert current.CURRENT_VIEW_NAMES == ("front", "left", "right", "rear")
    assert len(images) == 4
    assert all(actual is expected for actual, expected in zip(images, views))
    assert videos == []
    text = "".join(item.get("text", "") for item in content)
    assert "PAST_ACTION" in text and "PAST_SUMMARY" in text


@pytest.mark.parametrize("view_count", [0, 1, 2, 3])
def test_current_four_views_reject_missing_views(view_count):
    with pytest.raises(ValueError, match="current_views"):
        build_prompt_turn(
            current, instruction="go", frames=[object()], sub_mode=3,
            current_view_images=[object() for _ in range(view_count)],
            current_view_names=current.CURRENT_VIEW_NAMES[:view_count],
        )


def test_parent_keeps_history_and_front_only_fallback():
    frames = [object() for _ in range(10)]
    _, images, videos, _ = build_prompt_turn(
        history, instruction="go", frames=frames, sub_mode=3,
    )
    assert history.NUM_UNDERSTANDER_IMAGES == 10
    assert images == [frames[-1]]
    assert len(videos) == 1
    assert videos[0] == frames[:-1]
