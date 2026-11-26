#!/usr/bin/env python3
"""Evaluate RAG cases with the RAGAS collections API."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


async def evaluate_case(case: dict[str, Any], *, model: str) -> dict[str, Any]:
    """Score one RAG response using the RAGAS metrics appropriate to this schema."""
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextPrecision, Faithfulness
    import litellm

    litellm.api_key = os.environ["GROQ_API_KEY"]
    llm = llm_factory(f"groq/{model}", provider="litellm", client=litellm.acompletion)

    retrieval_input = {
        "user_input": case["question"],
        "retrieved_contexts": case["retrieved_contexts"],
    }
    context_precision = ContextPrecision(llm=llm)
    faithfulness = Faithfulness(llm=llm)

    precision_result, faithfulness_result = await asyncio.gather(
        context_precision.ascore(reference=case["reference"], **retrieval_input),
        faithfulness.ascore(response=case["generated_answer"], **retrieval_input),
    )
    scores = {
        "context_precision": precision_result.value,
        "faithfulness": faithfulness_result.value,
    }
    return {
        "id": case["id"],
        "scores": scores,
        "average_score": sum(scores.values()) / len(scores),
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG cases with RAGAS.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Groq judge model")
    args = parser.parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is required to run RAGAS evaluation.")

    cases = json.loads(args.input.read_text(encoding="utf-8"))["cases"]
    results = [
        await evaluate_case(case, model=args.model)
        for case in cases
    ]
    averages = [result["average_score"] for result in results]
    report = {
        "framework": "ragas",
        "generated_at": datetime.now(UTC).isoformat(),
        "models": {"llm": f"groq/{args.model}"},
        "case_count": len(results),
        "average_score": sum(averages) / len(averages) if averages else 0.0,
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
