"""Random access to a flat frame index using only the episode catalogue."""

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from operator import index as integer_index


class EpisodeSteps(Sequence[tuple[int, int]]):
    def __init__(self, episodes: Iterable[tuple[int, int]]) -> None:
        self._ids: list[int] = []
        self._ends = [0]
        for episode_id, length in episodes:
            if length > 0:
                self._ids.append(int(episode_id))
                self._ends.append(self._ends[-1] + int(length))

    def __len__(self) -> int:
        return self._ends[-1]

    def __getitem__(self, index: int | slice) -> tuple[int, int] | list[tuple[int, int]]:
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        position = integer_index(index)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError(index)
        slot = bisect_right(self._ends, position) - 1
        return self._ids[slot], position - self._ends[slot]

    def __iter__(self) -> Iterator[tuple[int, int]]:
        for slot, episode_id in enumerate(self._ids):
            for frame in range(self._ends[slot + 1] - self._ends[slot]):
                yield episode_id, frame
