"""Two visual views of the same complete navigation episodes, kept on CPU."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import torch

from enactive.core.common.trajectory_sequence_collator import TrajectorySequenceCollator
from enactive.core.common.decoded_images import DecodedImageSequence, DeferredImageTensor


class CurrentObservationCollator:
    """Restrict the understander's temporal image carrier to its current frame.

    The four named current cameras remain unchanged. The model selects this wrapper when its training contract requires
    current observations; teacher features retain their original history.
    """

    def __init__(self, base_collator):
        self.base_collator = base_collator

    def set_navigation_normalization(self, stats):
        self.base_collator.set_navigation_normalization(stats)

    def for_worker(self):
        prepare = getattr(self.base_collator, "for_worker", None)
        return type(self)(prepare() if callable(prepare) else self.base_collator)

    def __call__(self, features):
        current_features = []
        for feature in features:
            current = dict(feature)
            images = current.get("understander_images")
            if isinstance(images, DecodedImageSequence):
                current["understander_images"] = replace(images, frames=images.frames[-1:])
            elif images is not None:
                if not isinstance(images, (torch.Tensor, DeferredImageTensor)) or images.ndim != 5:
                    raise ValueError("current observations require understander_images [1,T,C,H,W]")
                current["understander_images"] = images[:, -1:]
            # Prepared visual history is replaced by the generator's recurrent state.
            for key in tuple(current):
                if key.startswith("visual_memory_"):
                    current.pop(key)
            current_features.append(current)
        batch = self.base_collator(current_features)
        deferred = batch.get("_deferred_collation")
        if deferred is not None:
            deferred.drop_visual_memory = True
        # current_only Video-ViT may still create a temporal side carrier. There
        # is no historical input in it, and it is unnecessary for current images.
        return {key: value for key, value in batch.items() if not key.startswith("visual_memory_")}


def _same_values(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, Mapping):
        return (
            isinstance(right, Mapping)
            and left.keys() == right.keys()
            and all(_same_values(left[key], right[key]) for key in left)
        )
    if isinstance(left, (tuple, list)):
        return (
            isinstance(right, (tuple, list))
            and len(left) == len(right)
            and all(_same_values(a, b) for a, b in zip(left, right))
        )
    return left == right


class TrajectoryDistillationCollator:
    """Only visual prompting differs; normalization and action carriers agree."""

    def __init__(self, student_collator, teacher_collator, *, tbptt_segment_length):
        self.student = TrajectorySequenceCollator(student_collator, tbptt_segment_length=tbptt_segment_length)
        self.teacher = TrajectorySequenceCollator(teacher_collator, tbptt_segment_length=tbptt_segment_length)

    def set_navigation_normalization(self, stats):
        self.student.set_navigation_normalization(stats)
        self.teacher.set_navigation_normalization(stats)

    def for_worker(self):
        worker = object.__new__(type(self))
        worker.student = self.student.for_worker()
        worker.teacher = self.teacher.for_worker()
        return worker

    def __call__(self, features):
        student = self.student(features)
        teacher = self.teacher(features)
        for key in ("step_mask", "action_loss_mask", "sequence_sample_meta"):
            if not _same_values(student[key], teacher[key]):
                raise ValueError(f"Teacher/Student sequence identity differs: {key}")
        for student_step, teacher_step in zip(student["sequence_steps"], teacher["sequence_steps"], strict=True):
            if not _same_values(student_step["action_input"], teacher_step["action_input"]):
                raise ValueError("Teacher/Student action/state/normalization carriers differ")
            # One canonical supervised carrier prevents later accidental drift.
            teacher_step["action_input"] = student_step["action_input"]
        student["teacher_sequence_steps"] = teacher["sequence_steps"]
        return student
