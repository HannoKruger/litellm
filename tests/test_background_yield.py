import pytest

from background_yield import LONGEST_REQUEST_SECONDS, QUIET_SECONDS, BackgroundYield
from litellm.proxy._types import ProxyException, UserAPIKeyAuth

SHARED_MODEL = "hannespc/some-model"
PERSON = UserAPIKeyAuth(key_alias="GeneralCoding")
BACKGROUND = UserAPIKeyAuth(key_alias="hindsight")


class _Clock:
    def __init__(self) -> None:
        self.now = 10_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def gate(clock: _Clock) -> BackgroundYield:
    return BackgroundYield(clock)


async def _ask(gate: BackgroundYield, key: UserAPIKeyAuth, call_id: str = "call", **request: object) -> None:
    data = {"model": SHARED_MODEL, "litellm_call_id": call_id, **request}
    await gate.async_pre_call_hook(key, None, data, "acompletion")


async def _refused_for(gate: BackgroundYield) -> int:
    with pytest.raises(ProxyException) as refusal:
        await _ask(gate, BACKGROUND)
    assert refusal.value.code == "429"
    return int(refusal.value.headers["retry-after"])


@pytest.mark.asyncio
async def test_background_work_runs_when_nobody_else_is_busy(gate):
    await _ask(gate, BACKGROUND, "first")
    await _ask(gate, BACKGROUND, "second")


@pytest.mark.asyncio
async def test_background_work_waits_while_a_person_is_served(gate, clock):
    await _ask(gate, PERSON)
    clock.now += QUIET_SECONDS * 2

    assert await _refused_for(gate) == QUIET_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["success", "failure", "refused before the model"])
async def test_background_work_resumes_after_the_quiet_time(gate, clock, ending):
    await _ask(gate, PERSON, "person")
    request = {"litellm_call_id": "person"}
    if ending == "success":
        await gate.async_log_success_event(request, None, None, None)
    elif ending == "failure":
        await gate.async_log_failure_event(request, None, None, None)
    else:
        await gate.async_post_call_failure_hook(request, RuntimeError(), PERSON)

    clock.now += QUIET_SECONDS / 2
    assert await _refused_for(gate) == QUIET_SECONDS / 2
    clock.now += QUIET_SECONDS / 2
    await _ask(gate, BACKGROUND)


@pytest.mark.asyncio
async def test_the_wait_is_always_long_enough_for_hindsight_to_defer(gate, clock):
    await _ask(gate, PERSON, "person")
    await gate.async_log_success_event({"litellm_call_id": "person"}, None, None, None)
    clock.now += QUIET_SECONDS - 1

    assert await _refused_for(gate) > 60


@pytest.mark.asyncio
async def test_one_finished_request_does_not_hide_another_still_running(gate, clock):
    await _ask(gate, PERSON, "short")
    await _ask(gate, PERSON, "long")
    await gate.async_log_success_event({"litellm_call_id": "short"}, None, None, None)
    clock.now += QUIET_SECONDS + 1

    await _refused_for(gate)


@pytest.mark.asyncio
async def test_a_request_whose_end_was_never_reported_stops_counting(gate, clock):
    await _ask(gate, PERSON)
    clock.now += LONGEST_REQUEST_SECONDS + 1

    await _ask(gate, BACKGROUND)


@pytest.mark.asyncio
async def test_other_models_neither_wait_nor_cause_waiting(gate):
    await _ask(gate, PERSON, model="deepinfra/some-model")
    await _ask(gate, BACKGROUND)
    await _ask(gate, PERSON)
    await _ask(gate, BACKGROUND, model="openai/text-embedding-3-small")


@pytest.mark.asyncio
async def test_a_background_request_a_person_waits_for_is_let_through(gate):
    await _ask(gate, PERSON)

    await _ask(gate, BACKGROUND, metadata={"tags": ["interactive"]})
