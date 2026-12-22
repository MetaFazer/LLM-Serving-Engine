"""Phase 0 environment verification script.

Checks Python, PyTorch, device availability, required packages, and verifies
that the official Hugging Face ``gpt2`` tokenizer and pretrained weights can
be loaded cleanly.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.config import EngineConfig, GPT2Config

REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "fastapi",
    "uvicorn",
    "httpx",
    "pytest",
    "matplotlib",
)


def main() -> None:
    print("=== Phase 0: Environment Verification ===")
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {sys.version.split()[0]}")
    print(f"PyTorch version   : {torch.__version__}")
    print(f"CUDA available    : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device       : {torch.cuda.get_device_name(0)}")
    else:
        print("Active device     : cpu")

    print("\n--- Required Packages ---")
    missing: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(pkg)
            version = getattr(module, "__version__", "unknown")
            print(f"  [OK] {pkg:<14} {version}")
        except ImportError:
            print(f"  [MISSING] {pkg}")
            missing.append(pkg)

    if missing:
        raise SystemExit(f"Missing required packages: {', '.join(missing)}")

    print("\n--- Config Sanity Check ---")
    model_cfg = GPT2Config()
    engine_cfg = EngineConfig(model_config=model_cfg)
    print(
        f"  GPT2Config   : layers={model_cfg.n_layer}, heads={model_cfg.n_head}, "
        f"n_embd={model_cfg.n_embd}, head_dim={model_cfg.head_dim}, "
        f"vocab={model_cfg.vocab_size}, max_pos={model_cfg.max_position_embeddings}"
    )
    print(
        f"  EngineConfig : block_size={engine_cfg.block_size}, "
        f"num_blocks={engine_cfg.num_blocks}, "
        f"capacity={engine_cfg.total_kv_token_capacity} tokens, "
        f"max_running={engine_cfg.max_running_requests}, device={engine_cfg.device}"
    )

    print("\n--- Loading GPT-2 Tokenizer & Weights ---")
    tokenizer = AutoTokenizer.from_pretrained(engine_cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(engine_cfg.model_name)
    model.eval()

    hf_cfg = model.config
    assert hf_cfg.n_layer == model_cfg.n_layer, f"n_layer mismatch: {hf_cfg.n_layer}"
    assert hf_cfg.n_head == model_cfg.n_head, f"n_head mismatch: {hf_cfg.n_head}"
    assert hf_cfg.n_embd == model_cfg.n_embd, f"n_embd mismatch: {hf_cfg.n_embd}"
    assert hf_cfg.vocab_size == model_cfg.vocab_size, f"vocab_size mismatch: {hf_cfg.vocab_size}"
    assert hf_cfg.n_positions == model_cfg.max_position_embeddings, (
        f"n_positions mismatch: {hf_cfg.n_positions}"
    )

    num_params = sum(p.numel() for p in model.parameters())
    sample = "Hello, world!"
    token_ids = tokenizer.encode(sample)
    print(f"  Tokenizer vocab   : {tokenizer.vocab_size}")
    print(f"  Sample encode     : {sample!r} -> {token_ids}")
    print(f"  Model parameters  : {num_params:,}")
    print("  Config match      : OK")
    print("\nPhase 0 verification PASSED.")


if __name__ == "__main__":
    main()
