from __future__ import annotations

import asyncio
from dataclasses import replace

import asyncpg
import pytest
from pydantic import BaseModel

from cubeloop import Agent, synthetic_user_message
from cubeloop.agent.types import AgentTool, AgentToolResult
from cubeloop.checkpointer.exceptions import RunAlreadyClaimedError
from cubeloop.checkpointer.memory import MemoryCheckpointer
from cubeloop.checkpointer.postgres import PostgresCheckpointer
from cubeloop.hitl.ask_user import ask_user_tool
from cubeloop.hitl.channel import CheckpointedChannel
from cubeloop.providers.base import AssistantMessage, TextContent, ToolCall, UserMessage
from cubeloop.providers.faux import FauxProvider
from cubeloop.session import (
    ExecutionBoundary,
    InputEnvelope,
    PromptExecutionRequest,
    RespondExecutionRequest,
    ResumeExecutionRequest,
)


def answer(text: str) -> AssistantMessage:
    return AssistantMessage(content=[TextContent(text=text)], stop_reason="end_turn")


async def pause(boundary: ExecutionBoundary) -> str:
    return "tool_jobs"


async def test_refuse_volatile_wait() -> None:
    provider = FauxProvider(provider_id="faux")
    provider.set_responses([answer("pending")])
    session = Agent(
        model=provider.model("faux-model"),
        checkpointer=MemoryCheckpointer(),
        thread_id="thread",
    ).session
    session.on_boundary = pause
    result = await session.execute(PromptExecutionRequest("r", "a", "start"))
    assert result.outcome == "failed"
    assert "durable" in result.error.message
    assert not result.checkpoint_committed


async def test_same_run_multiple_waits(pg_v4_dsn: str) -> None:
    calls = []

    class Args(BaseModel):
        key: str

    async def submit(tool_call_id, params, **kwargs):
        calls.append(params.key)
        return AgentToolResult(content=[TextContent(text="accepted")])

    provider = FauxProvider(provider_id="faux")
    provider.set_responses(
        [
            AssistantMessage(
                content=[
                    ToolCall(id=k, name="submit", arguments={"key": k}) for k in "AB"
                ],
                stop_reason="tool_use",
            )
        ]
    )
    async with PostgresCheckpointer(pg_v4_dsn) as cp:
        session = Agent(
            model=provider.model("faux-model"),
            checkpointer=cp,
            thread_id="thread",
            tools=[
                AgentTool(
                    name="submit", description="submit", parameters=Args, execute=submit
                )
            ],
        ).session
        events = []
        session.subscribe(events.append)

        async def save_state(boundary: ExecutionBoundary) -> str:
            assert boundary.kind == "tools"
            session.state_context["key"] = 42
            return "tool_jobs"

        session.on_boundary = save_state
        result = await session.execute(PromptExecutionRequest("r", "a", "start"))
        assert result.outcome == "suspended", result
        assert sorted(calls) == ["A", "B"]
        assert not any(e.event.type == "agent_end" for e in events)
        assert result.pending_request is None and result.checkpoint_committed
        wait = result.host_wait
        assert wait == await cp.load_host_wait("thread", "r")
        assert wait.boundary_seq == 4
        assert wait.kind == "tool_jobs"
        assert (await cp.load("thread")).extra == {"key": 42}
        with pytest.raises(RunAlreadyClaimedError):
            await cp.claim_run("thread", "another")
        with pytest.raises(RunAlreadyClaimedError):
            await cp.append("thread", [answer("stale write")])

    conn = await asyncpg.connect(pg_v4_dsn)
    try:
        assert await conn.fetchval("SELECT completed_at IS NULL FROM cubepi_runs")
    finally:
        await conn.close()

    seen = []

    async def model(messages, model):
        seen.append(messages)
        return answer("next")

    async def resume(request, *, thread="thread", again=False):
        async with PostgresCheckpointer(pg_v4_dsn) as cp:
            provider = FauxProvider(provider_id="faux")
            provider.set_responses([model])
            session = Agent(
                model=provider.model("faux-model"), checkpointer=cp, thread_id=thread
            ).session
            session.subscribe(events.append)
            if again:
                session.on_boundary = pause
            return await session.execute(request)

    def request_for(wait, event):
        item = InputEnvelope(
            event,
            synthetic_user_message(event, source="tool_job"),
            "steer",
            source="tool_job",
        )
        return ResumeExecutionRequest(
            "r", "a", wait.wait_version, wait.checkpoint_token, (item,)
        )

    first = request_for(wait, "A-ready")
    assert (await resume(first, thread="other")).outcome == "failed"
    assert (await resume(replace(first, wait_version=0))).outcome == "failed"
    assert (await resume(replace(first, checkpoint_token="bad"))).outcome == "failed"
    assert not seen
    pair = await asyncio.gather(resume(first, again=True), resume(first, again=True))
    assert sorted(r.outcome for r in pair) == ["failed", "suspended"], pair
    second = next(r.host_wait for r in pair if r.host_wait)
    assert second.wait_version > wait.wait_version and second.boundary_seq == 6
    assert (await resume(first)).outcome == "failed"
    assert (await resume(request_for(second, "A-ready"))).outcome == "failed"
    last = request_for(second, "B-ready")
    assert (await resume(last)).outcome == "completed"
    assert (await resume(last)).outcome == "failed"
    assert len(seen) == 2
    assert [messages[-1].content[0].text for messages in seen] == ["A-ready", "B-ready"]
    assert sorted(calls) == ["A", "B"]
    async with PostgresCheckpointer(pg_v4_dsn) as cp:
        history = await cp.snapshot("thread", after_run_id="r")
        assert [m.role for m in history] == [
            "user",
            "assistant",
            "tool_result",
            "tool_result",
            "user",
            "assistant",
            "user",
            "assistant",
        ]
        assert all(m.run_id == "r" for m in history)
        assert history[0].content[0].text == "start"
        assert (
            history[4].metadata["synthetic"] and "steer_id" not in history[4].metadata
        )
        assert await cp.load_host_wait("thread", "r") is None
    assert [
        e.event.input_id
        for e in events
        if e.event.type == "input_committed" and e.event.durability == "checkpoint"
    ] == ["A-ready", "B-ready"]


async def test_host_wait_after_hitl_batch(pg_v4_dsn: str) -> None:
    provider = FauxProvider(provider_id="faux")
    provider.set_responses(
        [
            AssistantMessage(
                content=[
                    ToolCall(
                        id="q",
                        name="ask_user",
                        arguments={
                            "questions": [{"key": "answer", "prompt": "Continue?"}]
                        },
                    )
                ],
                stop_reason="tool_use",
            )
        ]
    )
    async with PostgresCheckpointer(pg_v4_dsn) as cp:
        channel = CheckpointedChannel(checkpointer=cp, thread_id="t", run_id="r")
        session = Agent(
            model=provider.model("faux-model"),
            checkpointer=cp,
            thread_id="t",
            tools=[ask_user_tool(channel)],
            channel=channel,
        ).session
        session.on_boundary = pause
        questions = channel.subscribe()
        task = asyncio.create_task(
            session.execute(PromptExecutionRequest("r", "a", "ask"))
        )
        question = await asyncio.wait_for(anext(questions), timeout=5)
        await session.request_detach()
        pending = await task
        assert pending.pending_request and pending.host_wait is None
        assert await cp.load_host_wait("t", "r") is None
        result = await session.execute(
            RespondExecutionRequest("r", "a", {"answer": "yes"}, question.question_id)
        )
        assert result.outcome == "suspended" and result.pending_request is None
        assert result.host_wait and result.host_wait.boundary_seq == 3
        assert await cp.load_pending("t") is None
        data = await cp.load("t")
        assert data.messages[-1].tool_call_id == "q"
        await cp.mark_run_complete("t", "r")
        assert await cp.load_host_wait("t", "r") is None
        await cp.claim_run("t", "new-run")


@pytest.mark.parametrize("signal", [True, False])
async def test_ready_input_beats_wait_at_final_boundary(
    pg_v4_dsn: str, signal: bool
) -> None:
    provider = FauxProvider(provider_id="faux")
    provider.set_responses([answer("pending"), answer("done")])
    async with PostgresCheckpointer(pg_v4_dsn) as cp:
        session = Agent(
            model=provider.model("faux-model"),
            checkpointer=cp,
            thread_id="t",
        ).session
        events = []
        session.subscribe(events.append)
        item = InputEnvelope(
            "ev",
            UserMessage(content=[TextContent(text="ready")]),
            "steer",
            source="tool_job",
        )

        async def check(
            boundary: ExecutionBoundary,
        ) -> str | tuple[InputEnvelope, ...] | None:
            assert boundary.kind == "final"
            if boundary.message.content[0].text == "pending":
                if signal:
                    assert session.submit_input(item).status == "queued"
                    return "tool_jobs"
                return (item, item)
            return None

        session.on_boundary = check
        result = await session.execute(PromptExecutionRequest("r", "a", "start"))
        assert result.outcome == "completed"
        history = await cp.snapshot("t", after_run_id="r")
        assert [m.content[0].text for m in history] == [
            "start",
            "pending",
            "ready",
            "done",
        ]
        assert history[2].metadata == {
            "input_id": "ev",
            "input_mode": "steer",
            "synthetic": True,
            "synthetic_source": "tool_job",
        }
        assert [
            e.event.input_id for e in events if e.event.type == "input_committed"
        ] == ["ev"]
