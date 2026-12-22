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

    async def start(self) -> None:
        """Load model/tokenizer weights and launch the background step loop."""
        logger.info(
            "Loading %s on device=%s (block_size=%d, num_blocks=%d, max_running=%d)...",
            self.config.model_name,
            self.config.device,
            self.config.block_size,
            self.config.num_blocks,
            self.config.max_running_requests,
        )
        dtype = torch.float32 if self.config.dtype == "float32" else torch.float16
        tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        model = GPT2Model.from_pretrained_hf(
            self.config.model_name,
            device=self.config.device,
            dtype=dtype,
        )
        self.engine = ServingEngine(model=model, tokenizer=tokenizer, config=self.config)
        self._latest_metrics = self.engine.get_metrics()
        self._loop_task = asyncio.create_task(self._background_loop())
        logger.info("ServingEngine ready.")

    async def stop(self) -> None:
        """Gracefully cancel the background scheduler loop."""
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None
        logger.info("ServingEngine stopped.")

    async def submit(self, payload: GenerateRequest) -> tuple[str, asyncio.Queue[dict[str, object]]]:
        """Register a new request and wake the background step loop."""
        if self.engine is None:
            raise HTTPException(status_code=503, detail="Engine not initialized.")
        request_id = f"req-{uuid.uuid4().hex[:8]}"
        out_queue: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        self._queues[request_id] = out_queue
        await self._inbox.put(
            _PendingSubmission(
                request_id=request_id,
                payload=payload,
                out_queue=out_queue,
            )
        )
        self._wake_event.set()
        return request_id, out_queue

    def unregister(self, request_id: str) -> None:
        """Clean up queue entry once the SSE stream closes."""
        self._queues.pop(request_id, None)

    def get_metrics(self) -> dict[str, int | float]:
        """Return latest non-blocking scheduler and KV pool metrics snapshot."""
        snapshot = dict(self._latest_metrics)
        snapshot["waiting"] = int(snapshot.get("waiting", 0)) + self._inbox.qsize()
        return snapshot

    def _drain_inbox(self) -> None:
        """Move all newly submitted HTTP requests into the ServingEngine."""
        assert self.engine is not None
        while not self._inbox.empty():
            sub = self._inbox.get_nowait()
            try:
                self.engine.add_request(
                    prompt=sub.payload.prompt,
                    max_new_tokens=sub.payload.max_new_tokens,
                    temperature=sub.payload.temperature,
                    top_k=sub.payload.top_k,
                    request_id=sub.request_id,
                )
            except Exception as exc:
                logger.exception("Failed to enqueue request %s", sub.request_id)
                sub.out_queue.put_nowait({"error": str(exc), "finished": True})
                self._queues.pop(sub.request_id, None)

    async def _background_loop(self) -> None:
        """Drive ``ServingEngine.step()`` whenever requests are pending."""
        assert self.engine is not None
        while True:
            self._drain_inbox()
            if not self.engine.has_pending():
                self._latest_metrics = self.engine.get_metrics()
                self._wake_event.clear()
                # Re-check inbox before sleeping to avoid missed wakeups.
                if not self._inbox.empty():
                    continue
                await self._wake_event.wait()
                continue

            # Update metrics right after draining inbox so waiting/running are fresh.
            self._latest_metrics = self.engine.get_metrics()

            try:
                # Offload synchronous PyTorch compute so the asyncio loop stays responsive.
                outputs = await asyncio.to_thread(self.engine.step)
            except Exception as exc:
                logger.exception("Error during ServingEngine.step()")
                for rid, q in list(self._queues.items()):
                    await q.put({"error": str(exc), "finished": True})
                    self._queues.pop(rid, None)
                self._latest_metrics = self.engine.get_metrics()
                continue

            self._latest_metrics = self.engine.get_metrics()
            for req_id, token_text, is_finished in outputs:
                q = self._queues.get(req_id)
                if q is not None:
                    await q.put({"token": token_text, "finished": is_finished})
                if is_finished:
                    self._queues.pop(req_id, None)

            # Yield control so SSE writers flush chunks and new requests can enqueue.
            await asyncio.sleep(0)


service = EngineService()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await service.start()
    try:
        yield
    finally:
        await service.stop()


app = FastAPI(
    title="LLM Serving Engine",
    description="Continuous-batching, paged-KV GPT-2 small serving engine with SSE streaming.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {
        "status": "ok" if service.engine is not None else "initializing",
        "model": service.config.model_name,
        "device": service.config.device,
    }


@app.get("/metrics")
async def metrics() -> dict[str, int | float]:
    """Live scheduler and paged KV cache pool telemetry."""
    return service.get_metrics()


@app.post("/generate/stream")
async def generate_stream(request: GenerateRequest) -> StreamingResponse:
    """Enqueue a prompt and stream generated tokens over Server-Sent Events."""
    request_id, out_queue = await service.submit(request)

    async def event_generator() -> AsyncIterator[str]:
        try:
            while True:
                event = await out_queue.get()
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("finished", False):
                    break
        finally:
            service.unregister(request_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
