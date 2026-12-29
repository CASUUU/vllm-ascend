# SPDX-License-Identifier: Apache-2.0
"""Create one synthetic checkpoint locally, once per experiment."""

import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

if __name__ == "__main__":
    torch.manual_seed(1234)
    config = LlamaConfig(
        vocab_size=3072,
        hidden_size=3072,
        intermediate_size=6144,
        num_hidden_layers=2,
        num_attention_heads=24,
        num_key_value_heads=12,
        head_dim=128,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config).to(torch.bfloat16).eval()
    model.save_pretrained(Path(sys.argv[1]), safe_serialization=True)
