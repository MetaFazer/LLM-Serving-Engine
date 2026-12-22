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


