"""Optional semantic smoke on a local Ollama model using two hand-authored Russian examples."""

import os

import httpx
import pytest

from app.services.ml.contracts import TranscriptSegment
from app.services.search.boundaries import OllamaBoundarySelector, SentenceBoundarySearch


@pytest.mark.skipif(not os.getenv("CLIPTRACE_LIVE_BOUNDARY_MODEL"), reason="local model opt-in")
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Что решили сделать для клиентов?", (55, 60)),
        ("Какие жалобы поступили после обновления и какое решение приняли в итоге?", (0, 60)),
    ],
)
async def test_local_model_selects_a_complete_answer(query: str, expected: tuple[int, int]) -> None:
    sentences = (
        TranscriptSegment(0, 10, "После обновления клиенты стали жаловаться на двойные списания."),
        TranscriptSegment(10, 23, "Проверили банковские выписки и журнал платежей."),
        TranscriptSegment(
            23, 36, "Нашли причину. После таймаута повторный запрос создавал новый платёж."
        ),
        TranscriptSegment(36, 48, "Воспроизвели ошибку на стенде при медленном ответе банка."),
        TranscriptSegment(48, 55, "Дежурный оценил ущерб и доложил команде."),
        TranscriptSegment(55, 60, "Решили отключить новую форму и вернуть деньги клиентам."),
        TranscriptSegment(60, 67, "Следующая тема встречи — отпускной график."),
    )
    async with httpx.AsyncClient(
        base_url=os.getenv("BOUNDARY_OLLAMA_URL", "http://127.0.0.1:11434"),
        timeout=120,
        trust_env=False,
    ) as client:
        selector = OllamaBoundarySelector(client, os.environ["CLIPTRACE_LIVE_BOUNDARY_MODEL"])
        passage = await SentenceBoundarySearch(query, sentences, selector).refine(48, 60)
    assert passage is not None
    assert (passage.start_seconds, passage.end_seconds) == expected
