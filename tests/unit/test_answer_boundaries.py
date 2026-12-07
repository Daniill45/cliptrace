import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

import httpx
import pytest

from app.services.ml.contracts import TranscriptSegment
from app.services.search.base import VideoDescriptor
from app.services.search.boundaries import OllamaBoundarySelector, SentenceBoundarySearch
from app.services.search.hybrid import HybridFragmentSearchEngine, RetrievedFragmentCandidates
from tests.unit.test_hybrid_search import (
    FakeHybridStore,
    FakeQueryEmbedder,
    FakeReranker,
    _candidate,
)


async def search(
    handler: Callable[[httpx.Request], httpx.Response], *, timed: bool = True
) -> tuple[float, float, str | None] | None:
    sentences = tuple(TranscriptSegment(i * 5, i * 5 + 5, f"line {i}.") for i in range(24))
    seed = _candidate(1, start_seconds=40, end_seconds=55, transcript="anchor")
    store = FakeHybridStore(RetrievedFragmentCandidates((seed,), (), sentences if timed else ()))
    async with httpx.AsyncClient(
        base_url="http://selector.test", transport=httpx.MockTransport(handler)
    ) as client:
        engine = HybridFragmentSearchEngine(
            store=store,
            query_embedder=FakeQueryEmbedder(),
            reranker=FakeReranker(scores_by_document={"anchor": 2.0}),
            selector=OllamaBoundarySelector(client, "qwen3:8b"),
            padding_seconds=0,
        )
        hits = await engine.search(
            video=VideoDescriptor(uuid4(), 120, "example.mp4"), query="why?", limit=1
        )
    return (hits[0].start_seconds, hits[0].end_seconds, hits[0].preview_text) if hits else None


def decision(status: str, first: int | None = None, last: int | None = None) -> httpx.Response:
    body = json.dumps({"status": status, "first": first, "last": last})
    return httpx.Response(200, json={"message": {"content": body}})


async def test_contracts_and_expands_using_real_sentence_ids() -> None:
    seen: list[dict[str, Any]] = []

    def longer(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert not body["stream"] and not body["think"] and body["model"] == "qwen3:8b"
        assert body["format"]["additionalProperties"] is False
        payload = json.loads(body["messages"][1]["content"])
        seen.append(payload)
        if len(seen) == 1:
            return decision("need_right")
        return decision("complete", 9, 23)

    assert await search(lambda _: decision("complete", 9, 9)) == (45, 50, "line 9.")
    assert await search(longer) == (45, 120, " ".join(f"line {i}." for i in range(9, 24)))
    assert all("anchor" not in payload for payload in seen)
    assert [r[0] for r in seen[0]["sentences"]] == list(range(23))
    assert [r[0] for r in seen[1]["sentences"]] == list(range(24))


@pytest.mark.parametrize(
    ("spacing", "oversized_at", "expected_range"),
    [(1, None, (15, 136)), (30, None, (71, 80)), (1, 70, (71, 136)), (1, 80, (15, 80))],
)
async def test_first_call_offers_timed_context_and_preserves_a_short_answer(
    spacing: int, oversized_at: int | None, expected_range: tuple[int, int]
) -> None:
    sentences = tuple(
        TranscriptSegment(i * spacing, i * spacing + 1, "я" * 8000 if i == oversized_at else "ok")
        for i in range(150)
    )
    start = sentences[75].start_seconds
    windows = []

    def choose(request: httpx.Request) -> httpx.Response:
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        windows.append([row[0] for row in payload["sentences"]])
        assert "anchor" not in payload
        return decision("complete", 75, 75)

    async with httpx.AsyncClient(
        base_url="http://selector.test", transport=httpx.MockTransport(choose)
    ) as client:
        selector = OllamaBoundarySelector(client, "qwen3:8b")
        span = await SentenceBoundarySearch("moment?", sentences, selector).refine(start, start + 1)
    assert windows == [list(range(*expected_range))]
    assert span == sentences[75]


@pytest.mark.parametrize(
    "response",
    [
        decision("complete", -1, 9),
        decision("complete", 10, 9),
        decision("complete", 9, 23),
        decision("need_right", 8, 9),
        decision("need_left"),
        httpx.Response(200, json={"message": {"content": "not JSON"}}),
        httpx.Response(503),
    ],
)
async def test_invalid_or_unserviceable_decision_preserves_original_hit(
    response: httpx.Response,
) -> None:
    assert await search(lambda _: response) == (40, 55, "anchor")


@pytest.mark.parametrize("ids", [(None, None), (0, 0)])
async def test_no_match_and_legacy_index_are_distinct(ids: tuple[int | None, int | None]) -> None:
    assert await search(lambda _: decision("no_match", *ids)) is None

    def unexpected(_: httpx.Request) -> httpx.Response:
        pytest.fail("Old indexes must not call the selector")

    assert await search(unexpected, timed=False) == (40, 55, "anchor")


async def ranked_search(
    handler: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]], limit: int
) -> list[tuple[float, float]]:
    sentences = tuple(TranscriptSegment(i, i + 1, str(i)) for i in range(14))
    candidates = tuple(
        _candidate(i, start_seconds=i * 2, end_seconds=i * 2 + 2, transcript=f"seed{i}")
        for i in range(1, 6)
    )
    store = FakeHybridStore(RetrievedFragmentCandidates(candidates, (), sentences))
    async with httpx.AsyncClient(
        base_url="http://selector.test", transport=httpx.MockTransport(handler)
    ) as client:
        engine = HybridFragmentSearchEngine(
            store=store,
            query_embedder=FakeQueryEmbedder(),
            reranker=FakeReranker(scores_by_document={f"seed{i}": -i for i in range(1, 6)}),
            selector=OllamaBoundarySelector(client, "qwen3:8b"),
            padding_seconds=0,
        )
        hits = await engine.search(
            video=VideoDescriptor(uuid4(), 14, "v"), query="topic", limit=limit
        )
    return [(hit.start_seconds, hit.end_seconds) for hit in hits]


async def test_falls_through_rejected_and_duplicate_moments() -> None:
    replies = iter(
        [
            decision("no_match", 0, 0),
            decision("complete", 4, 6),
            decision("complete", 4, 6),
            decision("complete", 8, 8),
        ]
    )
    assert await ranked_search(lambda _: next(replies), 2) == [(4, 7), (8, 9)]


@pytest.mark.parametrize("failure", ["503", "deadline"])
async def test_late_failure_preserves_accepted_and_rejected_anchors(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    deadlines: list[float] = []
    timeout_at = asyncio.timeout_at

    def controlled_deadline(when: float) -> asyncio.Timeout:
        deadlines.append(when)
        if failure == "deadline" and len(deadlines) == 3:
            return timeout_at(asyncio.get_running_loop().time())
        return timeout_at(when)

    monkeypatch.setattr(asyncio, "timeout_at", controlled_deadline)

    async def choose(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return decision("complete", 3, 3)
        if calls == 2:
            return decision("no_match", 0, 0)
        if failure == "deadline":
            await asyncio.sleep(0)
            pytest.fail("The shared deadline should cancel the pending model call")
        return httpx.Response(503)

    assert await ranked_search(choose, 5) == [(3, 4), (6, 8), (8, 10), (10, 12)]
    assert calls == 3
    assert len(set(deadlines)) == 1
