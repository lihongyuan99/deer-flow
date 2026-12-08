"""Runtime anchor: tool-output budgeting must keep disk work off the loop."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain.agents.middleware.types import ModelRequest
from langchain_core.messages import ToolMessage

from deerflow.agents.middlewares import tool_output_budget_middleware as mw
from deerflow.agents.middlewares.tool_output_budget_middleware import (
    TOOL_OUTPUT_BLOB_KEY,
    ToolOutputBudgetMiddleware,
)
from deerflow.config.tool_output_config import ToolOutputConfig
from deerflow.storage import BlobRef

pytestmark = pytest.mark.asyncio


async def test_awrap_model_call_restores_a_blob_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data = b"complete tool output\n" * 200
    ref = BlobRef(
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
        kind="tool-output",
        content_type="text/plain; charset=utf-8",
    )
    virtual_path = "/mnt/user-data/outputs/.tool-results/remote_executor-tc-1.txt"
    message = ToolMessage(
        content=f"[Full remote_executor output saved to {virtual_path}]",
        name="remote_executor",
        tool_call_id="tc-1",
        additional_kwargs={
            TOOL_OUTPUT_BLOB_KEY: {
                "version": 1,
                "ref": ref.model_dump(mode="json", exclude_none=True),
                "virtual_path": virtual_path,
                "storage_subdir": ".tool-results",
                "encoding": "utf-8",
            }
        },
    )
    destination = tmp_path / ".tool-results" / "remote_executor-tc-1.txt"
    destination.parent.mkdir(parents=True)
    # A stale local copy forces stat + read + rewrite instead of the reuse fast path.
    destination.write_bytes(b"stale local copy")

    class SharedStore:
        def get_bytes(self, requested: BlobRef) -> bytes:
            assert requested == ref
            return data

    monkeypatch.setattr(mw, "get_blob_store_if_enabled", lambda: SharedStore())

    request = ModelRequest(
        model=None,
        messages=[message],
        tools=[],
        state={"thread_data": {"outputs_path": str(tmp_path)}},
    )

    async def handler(prepared: ModelRequest) -> list:
        assert prepared is request
        return []

    await ToolOutputBudgetMiddleware().awrap_model_call(request, handler)

    assert destination.read_bytes() == data


async def test_awrap_tool_call_externalizes_a_large_output_off_the_event_loop(
    tmp_path: Path,
) -> None:
    middleware = ToolOutputBudgetMiddleware(
        config=ToolOutputConfig(max_chars=1000, externalize_min_chars=1000),
    )
    content = "complete tool output\n" * 200
    runtime = SimpleNamespace(
        state={"thread_data": {"outputs_path": str(tmp_path)}},
        context={"thread_id": "thread-1"},
        config={},
    )
    request = SimpleNamespace(
        tool_call={"name": "remote_executor", "id": "call-1"},
        runtime=runtime,
    )

    async def handler(_request) -> ToolMessage:
        return ToolMessage(content=content, name="remote_executor", tool_call_id="call-1")

    result = await middleware.awrap_tool_call(request, handler)

    saved = list((tmp_path / ".tool-results").glob("remote_executor-*.txt"))
    assert len(saved) == 1
    assert saved[0].read_text(encoding="utf-8") == content
    assert "Full remote_executor output saved to" in result.content
