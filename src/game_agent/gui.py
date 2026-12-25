"""Tkinter desktop view for observing and steering the browser agent.

The view owns no agent logic.  A :class:`~game_agent.gui_runner.GuiRunner`
runs the session on a worker thread and publishes events on a queue; this
module periodically drains that queue, appends human-readable lines to the
log, updates the screenshot preview, and refreshes the status bar.

Only one browser is open at a time: a Start that follows a previous run
closes the browser of that run first.  The close happens on a worker
thread -- the Tk thread never waits for it -- and the run that was asked
for starts from the poll callback once the close is done.

Run the application with ``python -m game_agent.gui``.
"""

from __future__ import annotations

import math
import os
import queue
import threading
import time
import tkinter as tk
from dataclasses import dataclass, replace
from pathlib import Path
from tkinter import scrolledtext, ttk
from typing import Any

from PIL import Image, ImageTk

from game_agent.config import Settings, load_settings
from game_agent.gui_model import UsageTracker, format_event, preview_path
from game_agent.gui_runner import GuiRunner

_POLL_INTERVAL_MS = 150
_PREVIEW_MAX_SIZE = (720, 480)
_SHUTDOWN_TIMEOUT = 10.0
"""How long a runner gets to close its browser before the GUI gives up on it."""


@dataclass(frozen=True)
class _PendingRun:
    """A run that waits for the browser of the previous run to close."""

    url: str
    """The page the agent drives."""

    goal: str
    """The goal handed to the model."""

    settings: Settings
    """The agent's configuration."""

    viewport: tuple[int, int]
    """The browser viewport of the run, in CSS pixels."""

    vlm_overrides: dict[str, str] | None = None
    """Optional BYOK fields entered in the GUI; blank fields fall back to env."""


def _default_url() -> str:
    """Return the demo page as a ``file://`` URI."""
    return Path("examples/demo.html").resolve().as_uri()


def _read_prices() -> tuple[float | None, float | None]:
    """Read optional USD-per-million token prices from the environment.

    Cost is shown only when both prices are present and valid.  The model
    API key is deliberately never read by this module.
    """
    input_raw = os.environ.get("NVIDIA_PRICE_INPUT_PER_1M")
    output_raw = os.environ.get("NVIDIA_PRICE_OUTPUT_PER_1M")
    if input_raw is None or output_raw is None:
        return None, None
    try:
        input_price = float(input_raw)
        output_price = float(output_raw)
    except ValueError:
        return None, None
    if not math.isfinite(input_price) or not math.isfinite(output_price):
        return None, None
    if input_price < 0 or output_price < 0:
        return None, None
    return input_price, output_price


class GameAgentGui(tk.Tk):
    """Tk window for starting and observing an agent session."""

    def __init__(self) -> None:
        """Build the window and begin polling the runner queue."""
        super().__init__()
        self.title("Game Agent")
        self.geometry("1200x760")
        self.minsize(900, 600)

        self._url_var = tk.StringVar(value=_default_url())
        self._goal_var = tk.StringVar()
        self._width_var = tk.StringVar(value="1280")
        self._height_var = tk.StringVar(value="720")
        self._api_key_var = tk.StringVar()
        self._base_url_var = tk.StringVar()
        self._model_var = tk.StringVar()
        self._delay_min_var = tk.StringVar()
        self._delay_max_var = tk.StringVar()
        self._status_var = tk.StringVar(value="State: IDLE")

        self._runner: GuiRunner | None = None
        self._pending: _PendingRun | None = None
        self._events: queue.Queue[dict[str, Any]] = queue.Queue()
        self._usage = UsageTracker()
        self._input_price, self._output_price = _read_prices()
        self._runner_status = "idle"
        self._state_name = "IDLE"
        self._terminal_status: str | None = None
        self._cycles = 0
        self._remaining: int | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._closed = False

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(_POLL_INTERVAL_MS, self._poll)

    def _build_ui(self) -> None:
        """Create the controls, preview, log, and status bar."""
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        controls = ttk.Frame(self, padding=(8, 8, 8, 4))
        controls.grid(row=0, column=0, sticky="ew")
        controls.columnconfigure(1, weight=3)
        controls.columnconfigure(3, weight=3)

        ttk.Label(controls, text="URL").grid(row=0, column=0, padx=(0, 4))
        ttk.Entry(controls, textvariable=self._url_var, width=36).grid(
            row=0, column=1, sticky="ew", padx=(0, 8)
        )
        ttk.Label(controls, text="Goal").grid(row=0, column=2, padx=(0, 4))
        ttk.Entry(controls, textvariable=self._goal_var, width=36).grid(
            row=0, column=3, sticky="ew", padx=(0, 8)
        )
        ttk.Label(controls, text="W").grid(row=0, column=4, padx=(0, 4))
        ttk.Entry(controls, textvariable=self._width_var, width=6).grid(
            row=0, column=5, padx=(0, 8)
        )
        ttk.Label(controls, text="H").grid(row=0, column=6, padx=(0, 4))
        ttk.Entry(controls, textvariable=self._height_var, width=6).grid(
            row=0, column=7, padx=(0, 8)
        )

        buttons = ttk.Frame(controls)
        buttons.grid(row=0, column=8, sticky="e")
        self._start_button = ttk.Button(buttons, text="Start", command=self._start)
        self._pause_button = ttk.Button(buttons, text="Pause", command=self._pause)
        self._resume_button = ttk.Button(buttons, text="Resume", command=self._resume)
        self._stop_button = ttk.Button(buttons, text="Stop", command=self._stop)
        for button in (
            self._start_button,
            self._pause_button,
            self._resume_button,
            self._stop_button,
        ):
            button.pack(side="left", padx=(0, 4))

        byok = ttk.Frame(controls)
        byok.grid(row=1, column=0, columnspan=9, sticky="ew", pady=(6, 0))
        byok.columnconfigure(1, weight=2)
        byok.columnconfigure(3, weight=2)
        byok.columnconfigure(5, weight=2)
        ttk.Label(byok, text="API Key").grid(row=0, column=0, padx=(0, 4))
        ttk.Entry(byok, textvariable=self._api_key_var, width=28, show="*").grid(
            row=0, column=1, sticky="ew", padx=(0, 8)
        )
        ttk.Label(byok, text="Base URL").grid(row=0, column=2, padx=(0, 4))
        ttk.Entry(byok, textvariable=self._base_url_var, width=28).grid(
            row=0, column=3, sticky="ew", padx=(0, 8)
        )
        ttk.Label(byok, text="Model").grid(row=0, column=4, padx=(0, 4))
        ttk.Entry(byok, textvariable=self._model_var, width=22).grid(
            row=0, column=5, sticky="ew"
        )

        delay = ttk.Frame(controls)
        delay.grid(row=2, column=0, columnspan=9, sticky="ew", pady=(6, 0))
        delay.columnconfigure(1, weight=1)
        delay.columnconfigure(3, weight=1)
        ttk.Label(delay, text="Delay min (min)").grid(row=0, column=0, padx=(0, 4))
        ttk.Entry(delay, textvariable=self._delay_min_var, width=8).grid(
            row=0, column=1, sticky="w", padx=(0, 8)
        )
        ttk.Label(delay, text="Delay max (min)").grid(row=0, column=2, padx=(0, 4))
        ttk.Entry(delay, textvariable=self._delay_max_var, width=8).grid(
            row=0, column=3, sticky="w"
        )

        content = ttk.Frame(self, padding=(8, 4, 8, 4))
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, weight=3)
        content.columnconfigure(1, weight=2)
        content.rowconfigure(0, weight=1)

        preview_frame = ttk.LabelFrame(content, text="Preview", padding=4)
        preview_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)
        self._preview_label = ttk.Label(
            preview_frame,
            text="No preview yet",
            anchor="center",
        )
        self._preview_label.grid(row=0, column=0, sticky="nsew")

        log_frame = ttk.LabelFrame(content, text="Log", padding=4)
        log_frame.grid(row=0, column=1, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self._log = scrolledtext.ScrolledText(
            log_frame,
            wrap="word",
            width=48,
            height=24,
            state="disabled",
        )
        self._log.grid(row=0, column=0, sticky="nsew")

        status = ttk.Label(
            self,
            textvariable=self._status_var,
            anchor="w",
            padding=(8, 5),
            relief="sunken",
        )
        status.grid(row=2, column=0, sticky="ew")

        self._update_buttons()

    def _start(self) -> None:
        """Start a fresh session, after the previous browser is closed."""
        url = self._url_var.get().strip()
        goal = self._goal_var.get().strip()
        viewport = self._read_viewport()
        if not url:
            self._report_error("URL is required")
            return
        if not goal:
            self._report_error("Goal is required")
            return
        if viewport is None:
            return

        try:
            settings: Settings = load_settings()
        except (TypeError, ValueError) as exc:
            self._report_error(f"Invalid settings: {exc}")
            return

        delay = self._read_delay(
            (settings.model_delay_min_s, settings.model_delay_max_s)
        )
        if delay is None:
            return
        if delay != (settings.model_delay_min_s, settings.model_delay_max_s):
            settings = replace(
                settings,
                model_delay_min_s=delay[0],
                model_delay_max_s=delay[1],
            )

        pending = _PendingRun(
            url=url,
            goal=goal,
            settings=settings,
            viewport=viewport,
            vlm_overrides=self._read_vlm_overrides(),
        )
        if self._pending is not None:
            # A close is already on its way: only the latest run is kept,
            # so the runners never overlap.
            self._pending = pending
            return
        if self._runner is not None:
            # The browser of the previous run is still open: close it
            # first and start this run once the close is done.
            self._pending = pending
            self._runner_status = "stopping"
            self._terminal_status = "STOPPING"
            self._refresh_status()
            self._close_previous(self._runner)
            return
        self._launch(pending)

    def _close_previous(self, previous: GuiRunner) -> None:
        """Close the browser of *previous* off the Tk thread.

        The Tk thread never waits for the close: a worker thread shuts the
        previous runner down and reports back with a ``previous_closed``
        event, which the poll handles on the Tk thread.  The worker only
        touches the runner and the queue -- never a Tk method.
        """
        events = self._events

        def close() -> None:
            """Shut the previous runner down and report that it is done."""
            try:
                while not previous.is_closed:
                    previous.shutdown(timeout=_SHUTDOWN_TIMEOUT)
                    if not previous.is_closed:
                        time.sleep(0.05)
            finally:
                events.put({"event": "previous_closed"})

        threading.Thread(
            target=close,
            name="game-agent-gui-previous-shutdown",
            daemon=True,
        ).start()

    def _launch(self, pending: _PendingRun) -> None:
        """Create a runner for *pending* and start it on the Tk thread."""
        self._events = queue.Queue()
        self._usage = UsageTracker()
        self._runner_status = "starting"
        self._state_name = "IDLE"
        self._terminal_status = None
        self._cycles = 0
        self._remaining = None
        self._preview_photo = None
        self._preview_label.configure(image="", text="No preview yet")
        self._log.configure(state="normal")
        self._log.delete("1.0", "end")
        self._log.configure(state="disabled")
        self._refresh_status()

        runner = GuiRunner(self._events)
        try:
            runner.start(
                pending.url,
                pending.goal,
                pending.settings,
                viewport=pending.viewport,
                grid_step=100,
                vlm_overrides=pending.vlm_overrides,
            )
        except Exception as exc:
            self._runner = None
            self._report_error(f"Could not start the run: {exc}")
            return
        self._runner = runner
        self._refresh_status()

    def _start_pending(self) -> None:
        """Start the run that waited for the previous browser to close."""
        pending = self._pending
        self._pending = None
        if pending is None or self._closed:
            return
        self._launch(pending)

    def _pause(self) -> None:
        """Ask the current run to pause at its next cycle boundary."""
        if self._runner is not None:
            self._runner.pause()

    def _resume(self) -> None:
        """Resume the current paused run."""
        if self._runner is not None:
            self._runner.resume()

    def _stop(self) -> None:
        """Ask the current run to stop and close its browser."""
        if self._runner is not None:
            self._runner_status = "stopping"
            self._runner.stop()
            self._update_buttons()

    def _poll(self) -> None:
        """Drain all queued runner events and refresh the view."""
        if self._closed:
            return
        events = self._events
        try:
            while True:
                try:
                    event = events.get_nowait()
                except queue.Empty:
                    break
                self._handle_event(event)
                if self._events is not events:
                    # The run was replaced while the event was handled:
                    # the rest of the old queue belongs to a runner the
                    # view no longer shows.
                    break
        finally:
            self._refresh_status()
            self._update_buttons()
            if not self._closed:
                self.after(_POLL_INTERVAL_MS, self._poll)

    def _handle_event(self, event: dict[str, Any]) -> None:
        """Apply one runner event to the log, preview, and status."""
        kind = event.get("event") if isinstance(event, dict) else None
        if kind == "previous_closed":
            # The browser of the previous run is closed: the run that
            # waited for it can start now.
            self._start_pending()
            return
        self._append_log(format_event(event))

        if kind == "observation":
            path = preview_path(event.get("screenshot_path"))
            if path:
                self._show_preview(path)
        elif kind == "model":
            usage = event.get("usage")
            if not isinstance(usage, dict):
                usage = {
                    "prompt_tokens": event.get("prompt_tokens"),
                    "completion_tokens": event.get("completion_tokens"),
                    "total_tokens": event.get("total_tokens"),
                }
            self._usage.add(usage)
            self._refresh_status()
        elif kind == "status":
            status = event.get("status")
            if isinstance(status, str):
                self._runner_status = status
                if status not in {"running", "paused"}:
                    self._state_name = status.upper()
                if status == "stopped":
                    self._terminal_status = "STOPPED"
        elif kind == "session_end":
            state = event.get("state")
            if isinstance(state, str):
                self._state_name = state.removeprefix("State.").upper()
            cycles = event.get("cycles")
            if isinstance(cycles, int):
                self._cycles = cycles
            self._runner_status = "finished"
            self._terminal_status = "FINISHED"
        elif kind == "error":
            self._runner_status = "error"
            self._state_name = "ERROR"
            self._terminal_status = "ERROR"

    def _show_preview(self, path: str) -> None:
        """Load and display a screenshot, scaled to keep its aspect ratio."""
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail(_PREVIEW_MAX_SIZE, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image, master=self)
        except (OSError, ValueError, AttributeError, tk.TclError) as exc:
            self._append_log(f"preview unavailable: {exc}")
            return
        self._preview_photo = photo
        self._preview_label.configure(image=photo, text="")

    def _append_log(self, line: str) -> None:
        """Append one line to the read-only log."""
        self._log.configure(state="normal")
        self._log.insert("end", line + "\n")
        self._log.see("end")
        self._log.configure(state="disabled")

    def _report_error(self, message: str) -> None:
        """Show an error in the log and status bar without raising."""
        self._append_log(format_event({"event": "error", "message": message}))
        self._state_name = "ERROR"
        self._terminal_status = "ERROR"
        self._refresh_status()

    def _read_viewport(self) -> tuple[int, int] | None:
        """Read and validate the viewport dimensions from the entries."""
        try:
            width = int(self._width_var.get())
            height = int(self._height_var.get())
        except ValueError:
            self._report_error("Viewport width and height must be integers")
            return None
        if width <= 0 or height <= 0:
            self._report_error("Viewport width and height must be positive")
            return None
        return width, height

    def _read_delay(
        self, defaults: tuple[float, float] = (0.0, 0.0)
    ) -> tuple[float, float] | None:
        """Read the random-wait bounds in minutes and return them in seconds.

        When both fields are blank the configured defaults (environment or
        ``Settings``) are kept; a filled field overrides its bound, with a
        blank companion counting as zero minutes.
        """
        raw_min = self._delay_min_var.get().strip()
        raw_max = self._delay_max_var.get().strip()
        if not raw_min and not raw_max:
            return defaults
        try:
            low_min = float(raw_min or "0")
            high_min = float(raw_max or "0")
        except ValueError:
            self._report_error("Delay bounds must be numbers (minutes)")
            return None
        if not (math.isfinite(low_min) and math.isfinite(high_min)):
            self._report_error("Delay bounds must be finite numbers")
            return None
        if low_min < 0 or high_min < 0:
            self._report_error("Delay bounds must be non-negative")
            return None
        if low_min > high_min:
            self._report_error("Delay min must not exceed delay max")
            return None
        return low_min * 60.0, high_min * 60.0

    def _read_vlm_overrides(self) -> dict[str, str]:
        """Read the optional BYOK entries; blank fields are omitted."""
        overrides: dict[str, str] = {}
        for key, var in (
            ("api_key", self._api_key_var),
            ("base_url", self._base_url_var),
            ("model", self._model_var),
        ):
            value = var.get().strip()
            if value:
                overrides[key] = value
        return overrides

    def _refresh_status(self) -> None:
        """Refresh the status line from the session and usage tracker."""
        session = getattr(self._runner, "_session", None) if self._runner else None
        waiting_s = None
        if session is not None:
            cycles = getattr(session, "cycles", self._cycles)
            remaining = getattr(session, "remaining_actions", self._remaining)
            delay_remaining = getattr(session, "delay_remaining_s", 0.0)
            if isinstance(delay_remaining, (int, float)) and delay_remaining > 0:
                waiting_s = float(delay_remaining)
            if isinstance(cycles, int):
                self._cycles = cycles
            if isinstance(remaining, int):
                self._remaining = remaining
            if self._terminal_status is None:
                state = getattr(session, "state", None)
                state_name = getattr(state, "name", str(state))
                self._state_name = state_name.upper()

        if self._terminal_status is not None:
            state = self._terminal_status
        elif self._runner_status == "paused":
            state = f"PAUSED ({self._state_name})"
        else:
            state = self._state_name

        remaining_text = "—" if self._remaining is None else str(self._remaining)
        tokens = (
            f"{self._usage.total_tokens:,} "
            f"({self._usage.prompt_tokens:,} in / "
            f"{self._usage.completion_tokens:,} out)"
        )
        parts = [
            f"State: {state}",
            f"Cycles: {self._cycles}",
            f"Remaining: {remaining_text}",
        ]
        if waiting_s is not None:
            parts.append(f"waiting {waiting_s:.1f}s")
        parts.append(f"Tokens: {tokens}")
        cost = self._usage.cost_usd(self._input_price, self._output_price)
        if cost is not None:
            parts.append(f"Cost: ${cost:.6f}")
        self._status_var.set(" | ".join(parts))

    def _update_buttons(self) -> None:
        """Enable controls that can act on the runner's current state."""
        running = self._runner is not None and self._runner.is_running
        self._pause_button.configure(
            state="normal" if running and self._runner_status != "paused" else "disabled"
        )
        self._resume_button.configure(
            state="normal" if running and self._runner_status == "paused" else "disabled"
        )
        self._stop_button.configure(
            state="normal" if self._runner is not None else "disabled"
        )

    def _close(self) -> None:
        """Stop the runner and close the window without blocking Tk."""
        self._closed = True
        # A run that waits for the previous browser to close must not
        # start once the window is gone.
        self._pending = None
        try:
            runner = self._runner
            if runner is not None:
                runner.stop()
                threading.Thread(
                    target=lambda: runner.shutdown(timeout=_SHUTDOWN_TIMEOUT),
                    name="game-agent-gui-shutdown",
                    daemon=False,
                ).start()
        finally:
            self.destroy()


def main() -> None:
    """Open the desktop GUI."""
    app = GameAgentGui()
    app.mainloop()


if __name__ == "__main__":
    main()
