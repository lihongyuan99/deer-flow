"""The DeerMem retrieval-index startup warning must stat the memory volume off the loop.

Anchors the production offload in `app/gateway/deps.py:langgraph_runtime`,
where `_validate_memory_retrieval_index` is dispatched via
`await asyncio.to_thread(...)`. The check resolves both the index directory
and `storage_path`, and that volume is the network mount the warning is
about, so a direct call blocks the Gateway startup loop.
"""

from __future__ import annotations

import logging

import pytest
from fastapi import FastAPI

from app.gateway import deps
from deerflow.config.app_config import AppConfig


class _ReachedStreamBridge(Exception):
    pass


@pytest.mark.asyncio
async def test_lifespan_checks_the_retrieval_index_off_loop(monkeypatch, tmp_path, caplog):
    for name in ("GATEWAY_WORKERS", "WEB_CONCURRENCY", "DEER_FLOW_MULTI_INSTANCE"):
        monkeypatch.delenv(name, raising=False)
    config = AppConfig(
        sandbox={"use": "deerflow.sandbox.local:LocalSandboxProvider"},
        database={"backend": "postgres"},
        agent_storage={"backend": "db"},
        run_ownership={"heartbeat_enabled": True},
        run_events={"backend": "db"},
        stream_bridge={"type": "redis"},
        deployment={"multi_instance": True},
    )
    # The default fts5 index location, {storage_path}/.retrieval, sits inside
    # the shared memory volume, so the warning path resolves both paths.
    config.memory.backend_config["storage_path"] = str(tmp_path)

    def reached_bridge(_config):
        raise _ReachedStreamBridge

    # Stop right after the validators, before any runtime resource opens.
    monkeypatch.setattr("deerflow.runtime.make_stream_bridge", reached_bridge)
    with caplog.at_level(logging.WARNING, logger="app.gateway.deps"), pytest.raises(_ReachedStreamBridge):
        async with deps.langgraph_runtime(FastAPI(), config):
            pytest.fail("the stream-bridge sentinel must abort startup")

    messages = [record.getMessage() for record in caplog.records]
    assert any("retrieval_index_path" in message and str(tmp_path) in message for message in messages), "the warning branch must run: it is the only path that resolves the shared volume"
