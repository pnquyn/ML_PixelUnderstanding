from __future__ import annotations

import torch


@torch.no_grad()
def greedy_decode_tokens(model, context: torch.Tensor, bos_token: int, steps: int) -> torch.Tensor:
    tokens = torch.full((context.size(0), 1), bos_token, dtype=torch.long, device=context.device)
    for _ in range(steps - 1):
        logits = model(context, tokens)
        next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
        tokens = torch.cat([tokens, next_token], dim=1)
    return tokens


def load_predictor_bundle(predictor_checkpoint, tokenizer_checkpoint, device):
    predictor_state = torch.load(predictor_checkpoint, map_location=device)
    tokenizer_state = torch.load(tokenizer_checkpoint, map_location=device)
    return predictor_state, tokenizer_state
