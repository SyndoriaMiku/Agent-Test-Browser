"""Closed-loop session: observe -> decide -> validate -> act -> verify.

``Session`` drives one agent session over an already-open controller and a
vision-language model.  Every cycle walks exactly the lifecycle the
``StateMachine`` table allows -- ``IDLE -> OBSERVING -> DECIDING ->
VALIDATING -> ACTING -> VERIFYING -> OBSERVING`` -- and every exit path
runs ``controller.release_all()``, so no key or button is left held down.

The loop is bounded by its safety limits: a failed action or an unchanged
screen extends the failure streak (and routes through ``RECOVERING``), the
same action ending on the same screen over and over is a repetition, the
action budget and the cycle limit stop the session, and :meth:`Session.stop`
ends it at the next cycle boundary.  Whenever the session cannot continue
on its own it asks the user for help (``NEEDS_USER``).

The session can be held at a cycle boundary with :meth:`Session.pause` and
released again with :meth:`Session.resume`; :meth:`Session.stop` always wins
over a pause.  The read-only properties :attr:`Session.state`,
:attr:`Session.cycles` and :attr:`Session.remaining_actions` expose the
session's progress without reaching into its internals.

Time and sleeping are injected (``clock``/``sleep``) so the loop is
deterministic in tests.  The minimum interval between two actions is waited
out *before* the decision is validated: the validator would otherwise reject
the action as ``RATE_LIMITED`` because the last action was too recent.
"""

import asyncio
import contextlib
import hashlib
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from game_agent.config import Settings
from game_agent.logging import SessionLogger
from game_agent.observation import Observation
from game_agent.overlay import add_coordinate_grid
from game_agent.schema import Action, Decision, DoneAction, UncertainAction
from game_agent.session_state import Clock, MonotonicClock, SessionState
from game_agent.state import State, StateMachine
from game_agent.validation import ValidationResult, validate
from game_agent.vlm import VLMError

_PACE_MARGIN_S = 1e-6
"""Seconds slept on top of the remaining interval.

The validator rejects an action when less than ``min_action_interval_ms``
passed since the previous one.  Floating-point rounding can leave the
interval a fraction of a microsecond short, so the pace sleeps a hair
longer and the wait is never borderline.
"""

_DELAY_POLL_S = 0.5
"""Slice used while waiting between model calls.

Sleeping in short slices lets Pause freeze the countdown and Stop end the
wait without the next model call.
"""

_UNCHANGED_EXEMPT_ACTIONS = frozenset({"wait", "move", "release"})
"""Actions that cannot change the screen.

``wait``/``move``/``release`` leave the pixels untouched by design, so an
unchanged screenshot after one of them is not a failure.  Every other
executable action (``click``/``drag``/``wheel``/``press``/``hold``) is
supposed to change the screen, and an unchanged one counts as a failure.
"""


class ControllerProtocol(Protocol):
    """The part of the browser controller a session drives."""

    async def screenshot(self) -> Observation: ...

    async def execute(self, action: Action) -> None: ...

    async def release_all(self) -> None: ...


class VLMProtocol(Protocol):
    """The part of the vision model a session asks."""

    async def decide(
        self, observation: Observation, goal: str, remaining_actions: int
    ) -> Decision: ...


@dataclass(frozen=True)
class SessionResult:
    """How a session ended.

    ``state`` is the lifecycle state the session finished in, ``cycles`` the
    number of cycles that ran, ``reason`` a short explanation of the end,
    and ``last_decision`` the last decision the model made (``None`` when
    the model never got to decide).
    """

    state: State
    cycles: int
    reason: str
    last_decision: Decision | None


def _screenshot_path(item: Observation | str | Path | None) -> str | None:
    """Return the screenshot path of *item* (an observation or a path)."""
    if isinstance(item, Observation):
        return item.screenshot_path
    return None if item is None else str(item)


def _image_bytes(image: Observation | str | Path | None) -> bytes | None:
    """Return the raw bytes of an image, or ``None`` when it cannot be read."""
    path = _screenshot_path(image)
    if path is None:
        return None
    try:
        return Path(path).read_bytes()
    except OSError:
        return None


def _image_changed(
    before: Observation | str | Path | None,
    after: Observation | str | Path | None,
) -> bool:
    """Whether the screen changed between two screenshots.

    The two PNG files are compared byte-for-byte: Playwright renders an
    unchanged screen to the same bytes, so any difference means the screen
    changed.  A missing screenshot counts as changed -- the session cannot
    prove otherwise, and calling it unchanged would hide a broken capture.
    """
    before_bytes = _image_bytes(before)
    after_bytes = _image_bytes(after)
    if before_bytes is None or after_bytes is None:
        return True
    return before_bytes != after_bytes


def _image_digest(image: Observation | str | Path | None) -> bytes:
    """Return the SHA-256 digest of an image; empty when it cannot be read."""
    data = _image_bytes(image)
    return b"" if data is None else hashlib.sha256(data).digest()


class Session:
    """One closed-loop agent session.

    The controller must already be open; the session never opens or closes
    the browser.  It owns the lifecycle (``StateMachine``), the counters
    (``SessionState``), and the optional JSONL log.
    """

    def __init__(
        self,
        controller: ControllerProtocol,
        vlm: VLMProtocol,
        settings: Settings,
        *,
        logger: SessionLogger | None = None,
        max_consecutive_failures: int = 3,
        repeat_limit: int = 3,
        grid_step: int | None = 100,
        clock: Clock | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        """Store the collaborators and the session limits.

        Args:
            controller: The browser controller to drive.
            vlm: The vision model that turns an observation into a decision.
            settings: Viewport geometry, policy limits and budgets.
            logger: Optional JSONL session log; without it nothing is logged.
            max_consecutive_failures: Failures tolerated before the session
                asks the user for help.
            repeat_limit: How often the same action may repeat in a row
                before the session asks the user for help.
            grid_step: Spacing (CSS pixels) of the coordinate grid drawn onto
                the screenshot the model sees; ``None`` disables the grid.
            clock: Time source; defaults to a monotonic clock.
            sleep: Awaitable sleep; defaults to :func:`asyncio.sleep`.
        """
        self._controller = controller
        self._vlm = vlm
        self._settings = settings
        self._logger = logger
        self._max_consecutive_failures = max_consecutive_failures
        self._repeat_limit = repeat_limit
        self._grid_step = grid_step
        self._clock: Clock = MonotonicClock() if clock is None else clock
        self._sleep: Callable[[float], Awaitable[None]] = (
            asyncio.sleep if sleep is None else sleep
        )
        self._state = SessionState(settings, clock=self._clock)
        self._machine = StateMachine()
        self._stopped = False
        self._paused = False
        self._cycles = 0
        self._last_decision: Decision | None = None
        self._repeat_counts: dict[tuple[str, bytes], int] = {}
        self._repeat_key: tuple[str, bytes] | None = None
        self._last_obs: Observation | None = None
        self._delay_remaining_s = 0.0
        self._delay_total_s = 0.0

    async def run(self, goal: str, max_cycles: int = 50) -> SessionResult:
        """Run the loop until the session ends.

        The loop ends when the model reports the goal done, when it cannot
        act safely (the failure cap or the repeat limit is reached, or the
        model fails), when the action budget or the cycle limit is
        exhausted, or when :meth:`stop` is called.  A paused session waits
        at the cycle boundary until it is resumed or stopped.  Whatever
        ends it, ``controller.release_all()`` runs before ``run`` returns.

        Args:
            goal: The player-facing goal the model is asked to achieve.
            max_cycles: Upper bound on the number of cycles to run.

        Returns:
            The :class:`SessionResult` describing how the session ended.
        """
        reason = ""
        # The counter lives on the instance so it can be read while the
        # loop runs; it is reset here so a run always counts its own
        # cycles, exactly as the previous local counter did.
        self._cycles = 0
        try:
            while self._cycles < max_cycles:
                # The pause gate sits at the very top of the cycle, before
                # the stop check: a stop request always wins over a pause,
                # so a stopped session never waits for a resume.
                while self._paused and not self._stopped:
                    await self._sleep(0.1)

                if self._stopped:
                    self._machine.transition(State.STOPPED)
                    reason = "stop requested"
                    break

                if self._state.remaining_action_budget() <= 0:
                    self._machine.transition(State.STOPPED)
                    reason = "action budget exhausted"
                    break

                if self._cycles > 0 and await self._delay():
                    self._machine.transition(State.STOPPED)
                    reason = "stop requested"
                    break

                self._cycles += 1
                self._machine.transition(State.OBSERVING)
                await self._pace()
                try:
                    obs = await self._controller.screenshot()
                    vlm_obs = self._with_grid(obs)
                except Exception as exc:
                    # A broken capture or overlay cannot be recovered from:
                    # the lifecycle has no way back from OBSERVING.  Every
                    # controller/overlay error counts (a raw Playwright one
                    # included); cancellation is a BaseException and is not
                    # swallowed.
                    reason = f"screenshot failed ({exc})"
                    self._fail_observation()
                    break
                self._last_obs = obs
                self._log_observation(obs)

                self._machine.transition(State.DECIDING)
                try:
                    decision = await self._vlm.decide(
                        vlm_obs, goal, self._state.remaining_action_budget()
                    )
                except VLMError as exc:
                    reason = f"model error ({exc})"
                    self._machine.transition(State.NEEDS_USER)
                    break
                self._last_decision = decision
                self._log_decision(obs, decision)
                self._log_model(obs)

                self._machine.transition(State.VALIDATING)
                validation = validate(
                    decision,
                    self._state.snapshot(),
                    self._clock.now(),
                    self._settings,
                )
                if not validation.accepted:
                    self._machine.transition(State.NEEDS_USER)
                    reason = f"decision rejected ({validation.reason})"
                    break

                action = decision.action
                if isinstance(action, DoneAction):
                    self._machine.transition(State.DONE)
                    reason = "goal reported complete"
                    break
                if isinstance(action, UncertainAction):
                    self._machine.transition(State.NEEDS_USER)
                    reason = f"model is uncertain ({action.reason})"
                    break

                end = await self._act_and_verify(obs, action, validation)
                if end is not None:
                    reason = end
                    break
            else:
                # No branch broke out of the loop: the cycle limit ended it.
                self._machine.transition(State.STOPPED)
                reason = f"cycle limit reached ({max_cycles} cycles)"
        finally:
            await self._release_all()

        return SessionResult(
            state=self._machine.state,
            cycles=self._cycles,
            reason=reason,
            last_decision=self._last_decision,
        )

    @property
    def state(self) -> State:
        """The lifecycle state the session is in."""
        return self._machine.state

    @property
    def cycles(self) -> int:
        """How many cycles the session has run."""
        return self._cycles

    @property
    def remaining_actions(self) -> int:
        """How many actions are left before the session budget runs out."""
        return self._state.remaining_action_budget()

    @property
    def delay_remaining_s(self) -> float:
        """Seconds left in the current inter-model wait (0 when not waiting)."""
        return self._delay_remaining_s

    @property
    def delay_total_s(self) -> float:
        """Total seconds of the current inter-model wait (0 when not waiting)."""
        return self._delay_total_s

    def pause(self) -> None:
        """Ask the session to wait at the next cycle boundary.

        The session keeps its place: it wakes up and continues where it
        left off once :meth:`resume` is called.  A stop request always
        wins over a pause.
        """
        self._paused = True

    def resume(self) -> None:
        """Let a paused session continue at the next cycle boundary."""
        self._paused = False

    def stop(self) -> None:
        """Ask the session to stop at the next cycle boundary."""
        self._stopped = True

    async def _act_and_verify(
        self, obs: Observation, action: Action, validation: ValidationResult
    ) -> str | None:
        """Execute *action*, check what it did, and apply the safety rules.

        A controller failure (including a raw Playwright error) counts as a
        failure of the session: the failure cap decides whether the loop
        recovers or asks the user for help.  The screen comparison decides
        whether the action worked: an unchanged screen after a
        screen-affecting action is a failure, while ``wait``/``move``/
        ``release`` cannot change the pixels and are exempt.  The same
        action ending on the same screen over and over is a repetition and
        needs the user as well.

        Args:
            obs: The observation the action was decided from.
            action: The action to execute.
            validation: The validation outcome, logged with the action.

        Returns:
            The reason to end the session with, or ``None`` when the loop
            may continue with the next cycle.
        """
        self._machine.transition(State.ACTING)
        try:
            await self._controller.execute(action)
        except Exception as exc:
            # The attempt belongs in the log even when it failed: the log
            # records what the agent tried, not only what worked.  The
            # validation had already accepted the action, so the record
            # shows it as accepted.  Logging is best-effort here -- a
            # broken log must not mask the controller failure.
            with contextlib.suppress(Exception):
                self._log_action(obs, action, validation)
            if self._fail_action():
                return f"action failed ({exc}) (failure cap reached)"
            return None
        self._state.record(action, self._clock.now())
        self._log_action(obs, action, validation)

        self._machine.transition(State.VERIFYING)
        try:
            after = await self._controller.screenshot()
        except Exception as exc:
            if self._fail_action():
                return f"verification failed ({exc}) (failure cap reached)"
            return None

        changed = _image_changed(obs.screenshot_path, after.screenshot_path)
        self._log_verify(obs, changed)
        if changed:
            self._state.record_success()
            # Progress forgives earlier repetitions.
            self._repeat_counts.clear()
        elif action.type in _UNCHANGED_EXEMPT_ACTIONS:
            self._state.record_success()
        elif self._fail_action():
            return f"screen unchanged after {action.type} (failure cap reached)"

        repeats = self._record_repeat(action, after)
        if repeats >= self._repeat_limit:
            self._machine.transition(State.NEEDS_USER)
            return f"repeated action {action.type} ({repeats} times)"
        return None

    def _fail_observation(self) -> None:
        """Record a failure raised while observing; the session stops.

        The lifecycle offers no way back from ``OBSERVING``, so a failed
        capture ends the session in ``NEEDS_USER``.
        """
        self._state.record_failure()
        self._machine.transition(State.NEEDS_USER)

    def _fail_action(self) -> bool:
        """Record a failure raised while acting or verifying.

        The lifecycle moves through ``RECOVERING``; the failure cap turns
        the failure into ``NEEDS_USER``.

        Returns:
            True when the session must stop.
        """
        self._state.record_failure()
        self._machine.transition(State.RECOVERING)
        if self._state.consecutive_failures >= self._max_consecutive_failures:
            self._machine.transition(State.NEEDS_USER)
            return True
        return False

    def _record_repeat(self, action: Action, after: Observation) -> int:
        """Count how often the same action ended on the same screen in a row.

        The key is the action and the SHA-256 digest of the screen it
        produced.  A different key starts a new count, so only consecutive
        repetitions are counted.

        Args:
            action: The action that was executed.
            after: The observation captured after the action.

        Returns:
            How often this exact action/screen pair has occurred in a row.
        """
        key = (action.model_dump_json(), _image_digest(after))
        if key != self._repeat_key:
            self._repeat_counts.clear()
            self._repeat_key = key
        count = self._repeat_counts.get(key, 0) + 1
        self._repeat_counts[key] = count
        return count

    async def _pace(self) -> None:
        """Wait out the minimum interval since the last executed action."""
        last_action_at = self._state.last_action_at
        if last_action_at is None:
            return
        interval = self._settings.min_action_interval_ms / 1000
        elapsed = self._clock.now() - last_action_at
        if elapsed < interval:
            await self._sleep(interval - elapsed + _PACE_MARGIN_S)

    async def _delay(self) -> bool:
        """Wait a random interval between model calls.

        A fresh duration is drawn uniformly from
        ``[model_delay_min_s, model_delay_max_s]`` for every wait.  The
        wait sleeps in short slices so a paused session freezes the
        countdown (and resumes with the remainder) while a stopped
        session leaves immediately without the next model call.

        Returns:
            True when the session was stopped during the wait.
        """
        low = self._settings.model_delay_min_s
        high = self._settings.model_delay_max_s
        if high <= 0:
            return False
        chosen = random.uniform(low, high)
        self._delay_total_s = chosen
        self._delay_remaining_s = chosen
        self._log_delay(chosen)
        try:
            while self._delay_remaining_s > 0:
                if self._stopped:
                    return True
                if self._paused:
                    await self._sleep(_DELAY_POLL_S)
                    continue
                step = min(_DELAY_POLL_S, self._delay_remaining_s)
                await self._sleep(step)
                self._delay_remaining_s = max(0.0, self._delay_remaining_s - step)
            return self._stopped
        finally:
            self._delay_remaining_s = 0.0
            self._delay_total_s = 0.0

    def _log_delay(self, delay_s: float) -> None:
        """Record the chosen random wait when the logger supports it."""
        log_delay = getattr(self._logger, "log_delay", None)
        if self._logger is not None and callable(log_delay) and self._last_obs:
            log_delay(self._last_obs, delay_s)

    def _with_grid(self, obs: Observation) -> Observation:
        """Return the observation the model should see.

        The coordinate grid is drawn onto a copy of the screenshot, so the
        original capture stays untouched and the observation keeps its id.
        """
        if self._grid_step is None or obs.screenshot_path is None:
            return obs
        grid_path = add_coordinate_grid(
            obs.screenshot_path,
            step=self._grid_step,
            scale=obs.device_scale_factor,
        )
        return replace(obs, screenshot_path=grid_path)

    async def _release_all(self) -> None:
        """Release every held input; a failure here must not mask the result."""
        with contextlib.suppress(Exception):
            await self._controller.release_all()

    def _log_observation(self, obs: Observation) -> None:
        """Record the captured observation."""
        if self._logger is not None:
            self._logger.log_observation(obs)

    def _log_decision(self, obs: Observation, decision: Decision) -> None:
        """Record the decision made for *obs*."""
        if self._logger is not None:
            self._logger.log_decision(obs, decision)

    def _log_model(self, obs: Observation) -> None:
        """Record the model and its token usage when the model reports any.

        Both the model and its usage are read defensively: a vision model
        that does not report them simply produces no model record.
        """
        usage = getattr(self._vlm, "last_usage", None)
        if not usage:
            return
        log_model = getattr(self._logger, "log_model", None)
        if callable(log_model):
            log_model(obs, getattr(self._vlm, "model", None) or "", usage)

    def _log_action(
        self, obs: Observation, action: Action, result: ValidationResult
    ) -> None:
        """Record the executed action and its validation outcome."""
        if self._logger is not None:
            self._logger.log_action(obs, action, result)

    def _log_verify(self, obs: Observation, changed: bool) -> None:
        """Record whether the screen changed after the action."""
        if self._logger is not None:
            self._logger.log_verify(
                obs, changed, "screen changed" if changed else "screen unchanged"
            )
