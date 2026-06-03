"""RAGAS legacy (v0.2.x) API wrapper.

Tum LLM-as-judge metrikleri buradan calisir. OPENAI_API_KEY zorunludur.
Pahali LLM/embedding nesneleri lazy + cache'li sekilde olusturulur.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DEFAULT_LLM_MODEL = os.getenv("RAGAS_LLM_MODEL", "gpt-4o-mini")
DEFAULT_EMBEDDING_MODEL = os.getenv("RAGAS_EMBEDDING_MODEL", "text-embedding-3-small")


class MissingAPIKeyError(RuntimeError):
    """OPENAI_API_KEY tanimli degilken LLM-as-judge cagrisi yapilirsa firlatilir."""


def _require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise MissingAPIKeyError(
            "OPENAI_API_KEY tanimli degil. RAGAS metrikleri LLM-as-judge kullanir; "
            "bir OpenAI anahtari ayarlayin (.env veya ortam degiskeni)."
        )


@lru_cache(maxsize=4)
def _get_llm(model: str = DEFAULT_LLM_MODEL) -> Any:
    _require_api_key()
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper

    return LangchainLLMWrapper(ChatOpenAI(model=model, temperature=0))


@lru_cache(maxsize=4)
def _get_embeddings(model: str = DEFAULT_EMBEDDING_MODEL) -> Any:
    _require_api_key()
    from langchain_openai import OpenAIEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    return LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=model))


def _build_metrics(llm: Any, embeddings: Any, with_reference: bool) -> list[Any]:
    """Aktif RAGAS legacy metrik sinif isimleri (v0.2.x)."""
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    metrics: list[Any] = [
        Faithfulness(llm=llm),
        ResponseRelevancy(llm=llm, embeddings=embeddings),
    ]
    if with_reference:
        metrics.append(LLMContextPrecisionWithReference(llm=llm))
        metrics.append(LLMContextRecall(llm=llm))
    return metrics


def evaluate_sample(
    question: str,
    answer: str,
    contexts: list[str],
    reference: str | None = None,
    llm_model: str = DEFAULT_LLM_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, float]:
    """Tek bir RAG ornegini RAGAS legacy `evaluate()` ile skorlar.

    `reference` verilirse context precision/recall metrikleri de eklenir.
    Donen deger: metrik adi -> skor (float).
    """
    from ragas import EvaluationDataset, evaluate

    llm = _get_llm(llm_model)
    embeddings = _get_embeddings(embedding_model)
    with_reference = bool(reference and reference.strip())

    row: dict[str, Any] = {
        "user_input": question,
        "response": answer,
        "retrieved_contexts": list(contexts) if contexts else [],
    }
    if with_reference:
        row["reference"] = reference

    dataset = EvaluationDataset.from_list([row])
    metrics = _build_metrics(llm, embeddings, with_reference)

    result = evaluate(dataset=dataset, metrics=metrics, llm=llm, embeddings=embeddings)

    scores: dict[str, float] = {}
    for key, value in result.to_pandas().iloc[0].items():
        if key in ("user_input", "response", "retrieved_contexts", "reference"):
            continue
        try:
            scores[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return scores


def generate_testset(documents: list[str], n: int = 5) -> list[dict[str, Any]]:
    """RAGAS TestsetGenerator ile golden set (soru/cevap/context) uretir."""
    _require_api_key()
    from langchain_core.documents import Document
    from ragas.testset import TestsetGenerator

    llm = _get_llm()
    embeddings = _get_embeddings()

    docs = [Document(page_content=text) for text in documents if text and text.strip()]
    if not docs:
        return []

    generator = TestsetGenerator(llm=llm, embedding_model=embeddings)
    testset = generator.generate_with_langchain_docs(docs, testset_size=n)

    df = testset.to_pandas()
    records: list[dict[str, Any]] = df.to_dict(orient="records")
    return records
