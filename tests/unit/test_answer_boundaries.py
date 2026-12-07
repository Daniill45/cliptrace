import json
from collections.abc import Callable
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
    assert seen[0]["anchor"] == seen[1]["anchor"] == [8, 10]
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
        assert payload["anchor"] == [75, 75]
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
        decision("no_match", 8, 9),
        decision("need_left"),
        httpx.Response(200, json={"message": {"content": "not JSON"}}),
        httpx.Response(503),
    ],
)
async def test_invalid_or_unserviceable_decision_preserves_original_hit(
    response: httpx.Response,
) -> None:
    assert await search(lambda _: response) == (40, 55, "anchor")


async def test_no_match_and_legacy_index_are_distinct() -> None:
    assert await search(lambda _: decision("no_match")) is None

    def unexpected(_: httpx.Request) -> httpx.Response:
        pytest.fail("Old indexes must not call the selector")

    assert await search(unexpected, timed=False) == (40, 55, "anchor")


async def test_falls_through_rejected_and_duplicate_moments() -> None:
    sentences = tuple(TranscriptSegment(i, i + 1, str(i)) for i in range(12))
    candidates = tuple(
        _candidate(i, start_seconds=i * 2, end_seconds=i * 2 + 2, transcript=f"seed{i}")
        for i in range(1, 5)
    )
    store = FakeHybridStore(RetrievedFragmentCandidates(candidates, (), sentences))
    calls = []

    def choose(request: httpx.Request) -> httpx.Response:
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        first = payload["anchor"][0]
        calls.append(first)
        if first == 2:
            return decision("no_match")
        if first in (4, 6):
            return decision("complete", 4, 6)
        return decision("complete", 8, 8)

    async with httpx.AsyncClient(
        base_url="http://selector.test", transport=httpx.MockTransport(choose)
    ) as client:
        engine = HybridFragmentSearchEngine(
            store=store,
            query_embedder=FakeQueryEmbedder(),
            reranker=FakeReranker(scores_by_document={f"seed{i}": -i for i in range(1, 5)}),
            selector=OllamaBoundarySelector(client, "qwen3:8b"),
            padding_seconds=0,
        )
        hits = await engine.search(video=VideoDescriptor(uuid4(), 12, "v"), query="topic", limit=2)
    assert calls == [2, 4, 6, 8]
    assert [(hit.start_seconds, hit.end_seconds) for hit in hits] == [(4, 7), (8, 9)]
