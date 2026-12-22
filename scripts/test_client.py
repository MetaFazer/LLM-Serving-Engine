"""Async SSE client firing 6 concurrent prompts at the streaming server.

Demonstrates live interleaved token streaming, non-head-of-line-blocked
completion order (short prompts finish before long ones), and verifies that
``GET /metrics`` reports ``blocks_used == 0`` once all requests finish.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx

PROMPTS: list[tuple[str, str, int]] = [
    ("P1-short-6", "Continuous batching helps LLM servers", 6),
    ("P2-long-40", "In operating systems, virtual memory paging works by", 40),
    ("P3-short-8", "PyTorch makes building models", 8),
    ("P4-med-24", "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n", 24),
    ("P5-short-5", "The capital of France is", 5),
    ("P6-long-35", "Once upon a time, a curious systems engineer built", 35),
]


async def stream_prompt(
    client: httpx.AsyncClient,
    base_url: str,
    label: str,
    prompt: str,
    max_new_tokens: int,
    t0: float,
    completion_order: list[tuple[str, float, int]],
) -> str:
    """Send one prompt to ``/generate/stream`` and print tokens as they arrive."""
    payload = {
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "temperature": 0.0,
    }
    collected: list[str] = []
    first_token_at: float | None = None

    async with client.stream(
        "POST",
        f"{base_url}/generate/stream",
        json=payload,
        timeout=httpx.Timeout(120.0, connect=10.0),
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line or not line.startswith("data: "):
                continue
            event = json.loads(line[len("data: ") :])
            if "error" in event:
                raise RuntimeError(f"[{label}] server error: {event['error']}")

            tok = str(event.get("token", ""))
            finished = bool(event.get("finished", False))
            elapsed = time.perf_counter() - t0
            if first_token_at is None:
                first_token_at = elapsed
            collected.append(tok)
            print(
                f"  [{elapsed:6.2f}s] {label:<11} | {tok!r}"
                + ("  [DONE]" if finished else ""),
                flush=True,
            )
            if finished:
                completion_order.append((label, elapsed, len(collected)))
                break

    return "".join(collected)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrent SSE streaming test client")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="Base URL of the FastAPI server (default: http://127.0.0.1:8000)",
    )
    args = parser.parse_args()
    base_url = args.url.rstrip("/")

    async with httpx.AsyncClient() as client:
        health = (await client.get(f"{base_url}/health")).json()
        print(f"Server health : {health}")

        print(f"\nFiring {len(PROMPTS)} concurrent requests at {base_url}/generate/stream ...\n")
        t0 = time.perf_counter()
        completion_order: list[tuple[str, float, int]] = []

        tasks = [
            asyncio.create_task(
                stream_prompt(
                    client, base_url, label, prompt, max_new, t0, completion_order
                )
            )
            for label, prompt, max_new in PROMPTS
        ]
        outputs = await asyncio.gather(*tasks)

        print("\n=== Completion Order ===")
        for rank, (label, elapsed, n_tok) in enumerate(completion_order, start=1):
            print(f"  {rank}. {label:<11} | finished at {elapsed:6.2f}s | tokens={n_tok}")

        print("\n=== Final Generated Continuations ===")
        for (label, prompt, _), out in zip(PROMPTS, outputs):
            print(f"  [{label}] {prompt!r} -> {out!r}")

        metrics = (await client.get(f"{base_url}/metrics")).json()
        print("\n=== Final /metrics Snapshot ===")
        print(json.dumps(metrics, indent=2))
        assert metrics["blocks_used"] == 0, (
            f"Expected blocks_used == 0 after completion, got {metrics['blocks_used']}"
        )
        print("\nPASS: All 6 streams completed and blocks_used == 0.")


if __name__ == "__main__":
    asyncio.run(main())
