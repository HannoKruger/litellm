"""Make background jobs wait while anyone else uses a model on HannesPC.

HannesPC has one graphics card. llama-swap changes models only when the current one is idle, so a
steady background caller (Hindsight, the memory service) blocks every request for another model and
slows down requests for the same one.

A background request that arrives while someone else is busy waits here and continues as soon as the
last other request ends. After ``BACKGROUND_YIELD_LONGEST_HOLD_SECONDS`` it is refused with a 429 and a
``retry-after``, and Hindsight puts the whole job back in its queue until then. Requests already
running are left to finish.

Wiring (LiteLLM_Config.litellm_settings in the proxy DB)::

    callbacks: [..., "background_yield.gate"]

The state lives in this process, so it only works while the proxy runs one worker.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable, Mapping
from typing import Final

from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import ProxyException, UserAPIKeyAuth

SHARED_MODEL_PREFIX: Final = os.getenv("BACKGROUND_YIELD_MODEL_PREFIX", "hannespc/")
BACKGROUND_KEY_ALIASES: Final = frozenset(os.getenv("BACKGROUND_YIELD_KEY_ALIASES", "hindsight").split(","))
# Hindsight gives up on a call after 300 s, and the answer itself needs part of that.
LONGEST_HOLD_SECONDS: Final = float(os.getenv("BACKGROUND_YIELD_LONGEST_HOLD_SECONDS", "120"))
# Hindsight defers a job only when the wait is longer than its 60 s backoff limit.
RETRY_AFTER_SECONDS: Final = 90
# llama-swap requests end within 30 minutes, so an older entry is one whose end was never reported.
LONGEST_REQUEST_SECONDS: Final = 1800.0
# A background caller tags a request with this when a person is waiting for the answer.
INTERACTIVE_TAG: Final = "interactive"


class BackgroundYield(CustomLogger):
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__()
        self._clock: Final = clock
        self._running: Final[dict[str, float]] = {}  # mutable-ok: requests in flight change with every call
        self._someone_finished: Final = asyncio.Condition()

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict, call_type: str
    ) -> None:
        if not str(data.get("model") or "").startswith(SHARED_MODEL_PREFIX):
            return
        if user_api_key_dict.key_alias not in BACKGROUND_KEY_ALIASES:
            self._running[str(data.get("litellm_call_id"))] = self._clock()
            return
        if not _is_interactive(data) and not await self._nobody_else_is_busy():
            raise ProxyException(
                message="HannesPC is in use by someone else, so background work waits",
                type="rate_limit_error",
                param=None,
                code=429,
                headers={"retry-after": str(RETRY_AFTER_SECONDS)},
            )

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        await self._finish(kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        await self._finish(kwargs)

    async def async_post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        await self._finish(request_data)

    async def _finish(self, request: Mapping[str, object]) -> None:
        if self._running.pop(str(request.get("litellm_call_id")), None) is not None:
            async with self._someone_finished:
                self._someone_finished.notify_all()

    async def _nobody_else_is_busy(self) -> bool:
        try:
            async with asyncio.timeout(LONGEST_HOLD_SECONDS), self._someone_finished:
                await self._someone_finished.wait_for(self._is_free)
        except TimeoutError:
            return False
        return True

    def _is_free(self) -> bool:
        now: Final = self._clock()
        return not any(now - started < LONGEST_REQUEST_SECONDS for started in self._running.values())


def _is_interactive(data: Mapping[str, object]) -> bool:
    metadata: Final = data.get("metadata")
    tags: Final = metadata.get("tags") if isinstance(metadata, Mapping) else None
    return isinstance(tags, (list, tuple)) and INTERACTIVE_TAG in tags


gate: Final = BackgroundYield()
