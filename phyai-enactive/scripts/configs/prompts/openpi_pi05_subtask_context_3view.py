"""OpenPI pi0.5 three-view prompt with subtask and FAST-token supervision."""

from enactive.core.prompt.context_mix import prompt_sub_mode_for_inference
from scripts.configs.prompts.openpi_pi05_state_instruction import clean_instruction


NUM_UNDERSTANDER_IMAGES = 3
PROMPT_SERIALIZATION = "raw_text"
SYSTEM_PROMPT = None
DEFAULT_INFERENCE_CONTEXT_MIX = "cot_fut_gen=1.0"

USER_CONTENT_LAYOUT = [
    {"type": "images", "source": "prompt_images"},
    # This optional slot declares the shared action-tokenizer dependency. The
    # joint-position adapter currently supplies no historical action tokens.
    {"type": "hist_tokens", "optional": True},
    {"type": "text", "source": "user_text"},
]

USER_PROMPT_MODES = {
    0: "Task: {instruction}\nSubtask: ",
    1: "Task: {instruction}\nSubtask: ",
    2: "{instruction}\n",
    3: "{instruction}\n",
}


def format_user_text(
    instruction,
    summary_context="",
    sub_mode=None,
    inference=False,
    **_,
):
    if inference:
        sub_mode = prompt_sub_mode_for_inference(sub_mode)
    if sub_mode is None:
        raise ValueError("Pi0.5 subtask training prompt requires an explicit context sub-mode")
    try:
        template = USER_PROMPT_MODES[sub_mode]
    except KeyError as exc:
        raise ValueError(f"Unsupported prompt sub_mode: {sub_mode}") from exc
    text = template.format(instruction=clean_instruction(instruction))
    context = str(summary_context or "").strip()
    if not context:
        return text
    if sub_mode in {0, 1}:
        return text.replace("Subtask: ", f"{context}\nSubtask: ")
    return f"{text.rstrip()}\n{context}\n"


def format_cot_label(cot):
    """Serialize the canonical CoT field as a Pi0.5 semantic subtask label."""

    text = clean_instruction(cot)
    return f"{text}\n" if text else ""
