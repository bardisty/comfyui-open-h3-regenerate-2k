"""Human-readable stages alongside ComfyUI's numeric progress bar."""

import logging


def stage(message, *, level=logging.INFO):
    logging.log(level, "Open H3 %s", message)
    # Imports stay local for CLI tools, tests and hosts without a prompt server.
    try:
        from comfy_execution.utils import get_executing_context

        context = get_executing_context()
        if context is None:
            return
        from server import PromptServer

        PromptServer.instance.send_progress_text(message, context.node_id)
    except (ImportError, AttributeError, RuntimeError, OSError):
        logging.debug("Open H3 stage text unavailable", exc_info=True)
