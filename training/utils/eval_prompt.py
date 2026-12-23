EVAL_PROMPT_MODES = ("all", "point", "box", "text")


def apply_eval_prompt_mode(prompt_mode, point, box, text):
    """Remove unavailable prompt modalities instead of encoding sentinel coordinates."""
    prompt_mode = (prompt_mode or "all").lower()
    if prompt_mode not in EVAL_PROMPT_MODES:
        raise ValueError(
            f"prompt_mode must be one of {EVAL_PROMPT_MODES}, got {prompt_mode!r}"
        )
    if prompt_mode == "all":
        return point, box, text
    if prompt_mode == "point":
        return point, None, ""
    if prompt_mode == "box":
        return None, box, ""
    return None, None, text
