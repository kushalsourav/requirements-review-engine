"""AG-UI event stream for one review run.

Every job attempt is one AG-UI run (threadId = review id, runId = job id + attempt):

    RUN_STARTED
      STATE_SNAPSHOT                       pipeline state the UI renders
      STEP_STARTED  parse … STEP_FINISHED  each pipeline stage (+ STATE_DELTA with its result)
      STEP_STARTED  extract
        STEP_STARTED agent.model  TEXT_MESSAGE_* / REASONING_* / TOOL_CALL_*   ← streamed from
        STEP_STARTED agent.tools  TOOL_CALL_RESULT                               the LangGraph agent
        CUSTOM harness.*                                                         by ag-ui-langgraph
      STEP_FINISHED extract
      …
    RUN_FINISHED (result = summary)   or   RUN_ERROR (code = retrying | dead)

The sink hands each encoded event to a writer: in the worker that stores it and NOTIFYs
the API, which pushes it to the browser over SSE. In tests the writer is a list.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Callable

from ag_ui.core import (
    BaseEvent, CustomEvent, EventType, RunErrorEvent, RunFinishedEvent, RunStartedEvent,
    StateDeltaEvent, StateSnapshotEvent, StepFinishedEvent, StepStartedEvent, ToolCallResultEvent,
)

Writer = Callable[[dict], None]

PIPELINE = ["claim", "parse", "extract", "evaluator", "ground", "compare", "crosscheck", "audit", "gate", "review", "verify", "summarize", "report",
            "judge", "persist"]
# Events from the inner agent run that the outer review run already covers
# The inner agent's own RUN_* events are dropped: the job's run is the outer one. (An inner RUN_ERROR
# used to reach the UI as "attempt failed" although the job was not retried; the harness reports it
# in agent.summary.stop_reason instead.)
_DROP_INNER = {EventType.RUN_STARTED, EventType.RUN_FINISHED, EventType.RUN_ERROR, EventType.STATE_SNAPSHOT,
               EventType.MESSAGES_SNAPSHOT, EventType.RAW}


def encode(event: BaseEvent) -> dict:
    return event.model_dump(mode="json", by_alias=True, exclude_none=True)


class AguiSink:
    def __init__(self, writer: Writer, thread_id: str = "local", run_id: str = "local", source: str = "main"):
        self.writer, self.thread_id, self.run_id = writer, thread_id, run_id
        self._started: dict[str, float] = {}
        self.source = source
        self._buf: BaseEvent | None = None     # a pending, merged *_CONTENT delta
        self._buf_at = 0.0

    def send(self, event: BaseEvent) -> None:
        self.flush()
        self._write(event)

    def _write(self, event: BaseEvent) -> None:
        self.writer({**encode(event), "source": self.source, "ts": int(time.time() * 1000)})

    # Token-by-token deltas are merged into ~1/4 s chunks: one review used to write ~9,500 events,
    # nearly all one-token REASONING_MESSAGE_CONTENT rows. The text the UI shows is unchanged.
    _MERGE = (EventType.REASONING_MESSAGE_CONTENT, EventType.TEXT_MESSAGE_CONTENT)
    _MERGE_MS, _MERGE_CHARS = 250, 400

    def _merge(self, event: BaseEvent) -> None:
        b = self._buf
        if b is not None and b.type == event.type and b.message_id == event.message_id:
            self._buf = b.model_copy(update={"delta": b.delta + event.delta})
        else:
            self.flush()
            self._buf, self._buf_at = event, time.perf_counter()
        if ((time.perf_counter() - self._buf_at) * 1000 >= self._MERGE_MS
                or len(self._buf.delta) >= self._MERGE_CHARS):
            self.flush()

    def flush(self) -> None:
        if self._buf is not None:
            buf, self._buf = self._buf, None
            self._write(buf)

    def for_source(self, source: str):
        return AguiSink(self.writer, self.thread_id, self.run_id, source)

    # ---- run lifecycle ----
    def run_started(self, attempt: int = 1, max_attempts: int = 1) -> None:
        self.send(RunStartedEvent(type=EventType.RUN_STARTED, thread_id=self.thread_id, run_id=self.run_id))
        self.send(StateSnapshotEvent(type=EventType.STATE_SNAPSHOT, snapshot={
            "review_id": self.thread_id, "attempt": attempt, "max_attempts": max_attempts,
            "engine_version": __import__("reviewer.version", fromlist=["ENGINE_VERSION"]).ENGINE_VERSION,
            "requirements": {}, "pipeline": {name: {"status": "pending"} for name in PIPELINE}}))

    def run_finished(self, result: dict) -> None:
        self.send(RunFinishedEvent(type=EventType.RUN_FINISHED, thread_id=self.thread_id, run_id=self.run_id,
                                   result=result))

    def run_error(self, message: str, code: str) -> None:
        self.send(RunErrorEvent(type=EventType.RUN_ERROR, message=message, code=code))

    # ---- pipeline stages (called by the pipeline as emit / emit.start) ----
    def start(self, stage: str) -> None:
        self._started[stage] = time.perf_counter()
        self.send(StepStartedEvent(type=EventType.STEP_STARTED, step_name=stage))
        self._patch(stage, {"status": "running"})

    def __call__(self, stage: str, status: str = "ok", detail: dict | None = None,
                 duration_ms: float | None = None) -> None:
        """Stage result. Signature kept compatible with the pipeline's emit()."""
        if duration_ms is None and stage in self._started:
            duration_ms = (time.perf_counter() - self._started[stage]) * 1000
        self._patch(stage, {"status": status, "detail": detail or {},
                            "ms": round(duration_ms, 1) if duration_ms is not None else None})
        self.send(StepFinishedEvent(type=EventType.STEP_FINISHED, step_name=stage))

    def custom(self, name: str, value: Any) -> None:
        self.send(CustomEvent(type=EventType.CUSTOM, name=name, value=value))

    def _patch(self, stage: str, value: dict) -> None:
        self.patch(f"/pipeline/{stage}", value)

    def patch(self, path: str, value: Any) -> None:
        self.send(StateDeltaEvent(type=EventType.STATE_DELTA,
                                  delta=[{"op": "add", "path": path, "value": value}]))

    # ---- inner agent events (from ag-ui-langgraph) ----
    def forward(self, event: BaseEvent) -> None:
        if event.type in _DROP_INNER:
            return
        if event.type == EventType.CUSTOM and event.name == "harness.tool_result" and isinstance(event.value, dict):
            self.send(ToolCallResultEvent(type=EventType.TOOL_CALL_RESULT, message_id=f"harness_{uuid.uuid4().hex[:12]}",
                                          tool_call_id=event.value["tool_call_id"], content=event.value["content"],
                                          role="tool"))
            return
        if event.type in (EventType.STEP_STARTED, EventType.STEP_FINISHED):
            if "Middleware" in event.step_name:      # middleware hook nodes: internal plumbing, not agent steps
                return
            event = event.model_copy(update={"step_name": f"agent.{event.step_name}"})
        if event.type == EventType.CUSTOM and not isinstance(event.value, (dict, list, str, int, float, bool, type(None))):
            event = event.model_copy(update={"value": str(event.value)})
        if event.type in self._MERGE and getattr(event, "delta", None):
            self._merge(event)
            return
        self.send(event)
