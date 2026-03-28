from __future__ import annotations

import torch
import torch.nn as nn


class ContextToTokenPredictor(nn.Module):
    def __init__(
        self,
        codebook_size: int,
        max_target_tokens: int,
        d_model: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        num_heads: int,
    ) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.max_target_tokens = max_target_tokens
        self.d_model = d_model
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.num_heads = num_heads
        self.visual = nn.Sequential(
            nn.Conv2d(1, d_model // 2, kernel_size=3, stride=(2, 2), padding=1),
            nn.ReLU(),
            nn.Conv2d(d_model // 2, d_model, kernel_size=3, stride=(2, 2), padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 64)),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            batch_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        self.token_embedding = nn.Embedding(codebook_size + 1, d_model)
        self.position_embedding = nn.Embedding(max_target_tokens, d_model)
        self.output = nn.Linear(d_model, codebook_size)

    def encode_context(self, context: torch.Tensor) -> torch.Tensor:
        features = self.visual(context)
        batch, channels, height, width = features.shape
        sequence = features.permute(0, 3, 2, 1).reshape(batch, width * height, channels)
        return self.encoder(sequence)

    def forward(self, context: torch.Tensor, target_tokens: torch.Tensor) -> torch.Tensor:
        memory = self.encode_context(context)
        positions = torch.arange(target_tokens.size(1), device=target_tokens.device).unsqueeze(0)
        target = self.token_embedding(target_tokens) + self.position_embedding(positions)
        mask = torch.triu(
            torch.full(
                (target_tokens.size(1), target_tokens.size(1)),
                float("-inf"),
                device=target_tokens.device,
            ),
            diagonal=1,
        )
        decoded = self.decoder(tgt=target, memory=memory, tgt_mask=mask)
        return self.output(decoded)
