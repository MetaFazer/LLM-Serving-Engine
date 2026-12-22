"""FastAPI streaming server exposing the continuous-batching ServingEngine via SSE.

Endpoints:
  - ``POST /generate/stream``: accepts ``{prompt, max_new_tokens, temperature}``
    and streams Server-Sent Events ``data: {"token": "...", "finished": bool}``.
  - ``GET /health``: basic liveness probe.
  - ``GET /metrics``: live scheduler and paged KV pool utilization snapshot.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from engine.config import EngineConfig
from engine.model import GPT2Model
from engine.serving_engine import ServingEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("server.app")


class GenerateRequest(BaseModel):
    """Request payload for ``POST /generate/stream``."""

    prompt: str = Field(..., min_length=1, description="Input prompt text.")
    max_new_tokens: int = Field(
        default=32, ge=0, le=512, description="Maximum number of tokens to generate."
    )
    temperature: float = Field(
        default=0.0, ge=0.0, description="0.0 for greedy decoding; >0 for sampling."
    )
    top_k: Optional[int] = Field(
        default=None, ge=1, description="Optional top-k filter when temperature > 0."
    )


@dataclass
class _PendingSubmission:
    request_id: str
    payload: GenerateRequest
    out_queue: asyncio.Queue[dict[str, object]]


class EngineService:
    """Async coordinator owning the single ServingEngine instance and step loop."""

    def __init__(self, config: Optional[EngineConfig] = None) -> None:
        self.config = config or EngineConfig(
            block_size=int(os.getenv("LLM_BLOCK_SIZE", "16")),
            num_blocks=int(os.getenv("LLM_NUM_BLOCKS", "256")),
            max_running_requests=int(os.getenv("LLM_MAX_RUNNING", "16")),
            device=os.getenv("LLM_DEVICE", "cpu"),
            model_name=os.getenv("LLM_MODEL_NAME", "gpt2"),
        )
        self.engine: Optional[ServingEngine] = None
        self._inbox: asyncio.Queue[_PendingSubmission] = asyncio.Queue()
        self._queues: dict[str, asyncio.Queue[dict[str, object]]] = {}
        self._wake_event: asyncio.Event = asyncio.Event()
        self._loop_task: Optional[asyncio.Task[None]] = None
        self._latest_metrics: dict[str, int | float] = {
            "running": 0,
            "waiting": 0,
            "blocks_used": 0,
            "blocks_total": self.config.num_blocks,
            "blocks_free": self.config.num_blocks,
            "utilization_pct": 0.0,
            "fragmentation_waste_pct": 0.0,
            "total_steps": 0,
            "total_preemptions": 0,
            "total_generated_tokens": 0,
            "completed_requests": 0,
        }

