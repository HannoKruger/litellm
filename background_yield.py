"""Make background jobs wait while anyone else uses a model on HannesPC.

HannesPC has one graphics card. llama-swap changes models only when the current one is idle, so a
steady background caller (Hindsight, the memory service) blocks every request for another model and
slows down requests for the same one.

A background request that arrives while someone else is busy, or shortly after, is refused with a
429 and a ``retry-after``. Hindsight puts the whole job back in its queue until that time. Requests
already running are left to finish.

Wiring (LiteLLM_Config.litellm_settings in the proxy DB)::

    callbacks: [..., "background_yield.gate"]

The state lives in this process, so it only works while the proxy runs one worker.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Mapping
from typing import Final

from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import ProxyException, UserAPIKeyAuth

SHARED_MODEL_PREFIX: Final = os.getenv("BACKGROUND_YIELD_MODEL_PREFIX", "hannespc/")
BACKGROUND_KEY_ALIASES: Final = frozenset(os.getenv("BACKGROUND_YIELD_KEY_ALIASES", "hindsight").split(","))
QUIET_SECONDS: Final = float(os.getenv("BACKGROUND_YIELD_QUIET_SECONDS", "300"))
# Hindsight defers a job only when the wait is longer than its 60 s backoff limit.
SHORTEST_WAIT_SECONDS: Final = 90.0
# llama-swap requests end within 30 minutes, so an older entry is one whose end was never reported.
LONGEST_REQUEST_SECONDS: Final = 1800.0
# A background caller tags a request with this when a person is waiting for the answer.
INTERACTIVE_TAG: Final = "interactive"


class BackgroundYield(CustomLogger):
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__()
        self._clock: Final = clock
        self._running: Final[dict[str, float]] = {}  # mutable-ok: requests in flight change with every call
        self._last_finished = -math.inf

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict, call_type: str
    ) -> None:
        if not str(data.get("model") or "").startswith(SHARED_MODEL_PREFIX):
            return
        if user_api_key_dict.key_alias not in BACKGROUND_KEY_ALIASES:
            self._running[str(data.get("litellm_call_id"))] = self._clock()
            return
        wait: Final = self._seconds_to_wait()
        if wait > 0 and not _is_interactive(data):
            raise ProxyException(
                message="HannesPC is in use by someone else, so background work waits",
                type="rate_limit_error",
                param=None,
                code=429,
                headers={"retry-after": str(math.ceil(max(wait, SHORTEST_WAIT_SECONDS)))},
            )

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._finish(kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self._finish(kwargs)

    async def async_post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self._finish(request_data)

    def _finish(self, request: Mapping[str, object]) -> None:
        if self._running.pop(str(request.get("litellm_call_id")), None) is not None:
            self._last_finished = self._clock()

    def _seconds_to_wait(self) -> float:
        now: Final = self._clock()
        if any(now - started < LONGEST_REQUEST_SECONDS for started in self._running.values()):
            return QUIET_SECONDS
        self._running.clear()
        return self._last_finished + QUIET_SECONDS - now


def _is_interactive(data: Mapping[str, object]) -> bool:
    metadata: Final = data.get("metadata")
    tags: Final = metadata.get("tags") if isinstance(metadata, Mapping) else None
    return isinstance(tags, (list, tuple)) and INTERACTIVE_TAG in tags


gate: Final = BackgroundYield()
