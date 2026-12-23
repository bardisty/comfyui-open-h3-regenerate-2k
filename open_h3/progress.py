"""Human-readable stages alongside ComfyUI's numeric progress bar."""

import logging
import traceback
from contextlib import contextmanager
from contextvars import ContextVar

_warnings = ContextVar("open_h3_warnings", default=None)


def stage(message, *, level=logging.INFO):
    logging.log(level, "Open H3 %s", message)
    if level >= logging.WARNING and (seen := _warnings.get()) is not None:
        seen.append(message)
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


@contextmanager
def ready(message):
    """Finish with this message and any warnings. The node only shows its latest stage.

    ComfyUI keeps an error until the next run, and its traceback keeps every variable of the failed call. That
    can be tens of GB of frames and the disk space claimed for the result, which recovery needs.
    """
    seen = []
    token = _warnings.set(seen)
    try:
        yield
    except BaseException as exc:
        error = exc
        while error is not None:
            traceback.clear_frames(error.__traceback__)
            error = error.__cause__ or error.__context__
        raise
    finally:
        _warnings.reset(token)
    stage("   ".join([message, *seen]))


class Progress:
    """A progress bar that can start over. ComfyUI's own bar drops any value below the last one it sent."""

    def __init__(self, total=1):
        self.start(total)

    def start(self, total):
        from comfy.utils import ProgressBar

        self.total = total
        self._bar = ProgressBar(total)

    def update(self, value):
        self._bar.update_absolute(value)
