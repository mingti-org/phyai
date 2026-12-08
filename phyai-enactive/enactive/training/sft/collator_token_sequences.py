from __future__ import annotations

import torch

from enactive.core.prompt.markers import find_subsequence_span


def build_token_sequences(
    *,
    full_id_list,
    prompt_id_list,
    per_sample_labels: list[bool],
    any_has_labels: bool,
    geometry_marker_ids: list[int],
    cognitive_map_marker_ids: list[int],
    hist_codes_per_sample: list | None,
    fut_codes_per_sample: list | None,
    im_end_id: int,
    apply_context_mix: bool,
    fut_token_ids: list[int],
    delim_ids: dict,
    enable_prompt_only_branch_training: bool,
) -> dict[str, list]:
    """Build padded-ready VLM token, label, prompt, and geometry-span sequences."""
    processed_input_ids = []
    processed_labels = []
    processed_und_ar_masks = []
    processed_attention_mask = []
    processed_prompt_input_ids = []
    processed_prompt_attention_mask = []
    geometry_spans_full: list[tuple[int, int] | None] = []
    geometry_spans_prompt: list[tuple[int, int] | None] = []
    cognitive_map_spans_full: list[tuple[int, int] | None] = []
    cognitive_map_spans_prompt: list[tuple[int, int] | None] = []
    batch_size = len(per_sample_labels)

    def _to_ids(sample_ids):
        if isinstance(sample_ids, torch.Tensor):
            return sample_ids.tolist()
        return list(sample_ids)

    def _replace_hist_placeholders(ids_list, hist_codes):
        if not hist_codes or not delim_ids or "hist_placeholder" not in delim_ids:
            return ids_list
        placeholder_id = delim_ids["hist_placeholder"]
        replacements = [fut_token_ids[code] for code in hist_codes]
        replacement_idx = 0
        for idx in range(len(ids_list)):
            if ids_list[idx] == placeholder_id and replacement_idx < len(replacements):
                ids_list[idx] = replacements[replacement_idx]
                replacement_idx += 1
        return ids_list

    for idx in range(batch_size):
        full_ids = _to_ids(full_id_list[idx])
        full_geometry_span = find_subsequence_span(full_ids, geometry_marker_ids)
        full_cognitive_map_span = find_subsequence_span(full_ids, cognitive_map_marker_ids)
        use_labels_this_sample = per_sample_labels[idx]

        hist_codes_this = (
            hist_codes_per_sample[idx] if hist_codes_per_sample and idx < len(hist_codes_per_sample) else None
        )
        if apply_context_mix and hist_codes_this:
            full_ids = _replace_hist_placeholders(full_ids, hist_codes_this)

        prompt_len = 0
        if use_labels_this_sample:
            if len(full_ids) > 1 and full_ids[-1] != im_end_id and full_ids[-2] == im_end_id:
                full_ids = full_ids[:-1]

            prompt_ids = _to_ids(prompt_id_list[idx])
            prompt_geometry_span = find_subsequence_span(prompt_ids, geometry_marker_ids)
            prompt_cognitive_map_span = find_subsequence_span(prompt_ids, cognitive_map_marker_ids)
            if apply_context_mix and hist_codes_this:
                prompt_ids = _replace_hist_placeholders(prompt_ids, hist_codes_this)
            prompt_len = len(prompt_ids)
            label = [-100] * prompt_len + full_ids[prompt_len:]

            if enable_prompt_only_branch_training:
                processed_prompt_input_ids.append(torch.tensor(prompt_ids, dtype=torch.long))
                processed_prompt_attention_mask.append(torch.ones(len(prompt_ids), dtype=torch.long))
        else:
            label = [-100] * len(full_ids)
            prompt_geometry_span = full_geometry_span
            prompt_cognitive_map_span = full_cognitive_map_span
            if enable_prompt_only_branch_training:
                prompt_ids = _to_ids(prompt_id_list[idx]) if prompt_id_list is not None else full_ids
                prompt_geometry_span = find_subsequence_span(prompt_ids, geometry_marker_ids)
                prompt_cognitive_map_span = find_subsequence_span(prompt_ids, cognitive_map_marker_ids)
                processed_prompt_input_ids.append(torch.tensor(prompt_ids, dtype=torch.long))
                processed_prompt_attention_mask.append(torch.ones(len(prompt_ids), dtype=torch.long))

        if apply_context_mix and fut_token_ids:
            fut_codes = fut_codes_per_sample[idx] if fut_codes_per_sample else None
            if fut_codes is not None:
                fut_ids = (
                    [delim_ids["fut_start"]] + [fut_token_ids[code] for code in fut_codes] + [delim_ids["fut_end"]]
                )
            else:
                fut_ids = []

            if use_labels_this_sample:
                cot_label_ids = label[prompt_len:]
                label = [-100] * prompt_len + cot_label_ids + list(fut_ids)
            else:
                label = [-100] * len(full_ids) + list(fut_ids)

            full_ids = full_ids + fut_ids

            non_fut_len = len(full_ids) - len(fut_ids)
            if use_labels_this_sample:
                cot_len = non_fut_len - prompt_len
                ar_mask = [0] * prompt_len + [1] * cot_len + [2] * len(fut_ids)
            else:
                ar_mask = [0] * non_fut_len + [2] * len(fut_ids)
            processed_und_ar_masks.append(torch.tensor(ar_mask, dtype=torch.long))

        processed_input_ids.append(torch.tensor(full_ids, dtype=torch.long))
        processed_attention_mask.append(torch.ones(len(full_ids), dtype=torch.long))
        geometry_spans_full.append(full_geometry_span)
        geometry_spans_prompt.append(prompt_geometry_span)
        cognitive_map_spans_full.append(full_cognitive_map_span)
        cognitive_map_spans_prompt.append(prompt_cognitive_map_span)
        if any_has_labels or apply_context_mix:
            processed_labels.append(torch.tensor(label, dtype=torch.long))

    return {
        "input_ids": processed_input_ids,
        "labels": processed_labels,
        "und_ar_masks": processed_und_ar_masks,
        "attention_mask": processed_attention_mask,
        "prompt_input_ids": processed_prompt_input_ids,
        "prompt_attention_mask": processed_prompt_attention_mask,
        "geometry_spans_full": geometry_spans_full,
        "geometry_spans_prompt": geometry_spans_prompt,
        "cognitive_map_spans_full": cognitive_map_spans_full,
        "cognitive_map_spans_prompt": cognitive_map_spans_prompt,
    }
