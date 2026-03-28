import torch

from ocrfree.models.vqvae import VQVAE
from ocrfree.training import tokenizer_trainer
from ocrfree.training.tokenizer_trainer import compute_tokenizer_loss, train_one_tokenizer_epoch


def test_compute_tokenizer_loss_returns_scalar() -> None:
    model = VQVAE(in_channels=1, hidden_dim=64, codebook_size=512, code_dim=64)
    batch = torch.rand(2, 1, 32, 384)
    recon, _, q_loss = model(batch)
    loss = compute_tokenizer_loss(recon, batch, q_loss)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_train_one_tokenizer_epoch_casts_loss_inputs_to_float32(monkeypatch) -> None:
    captured: dict[str, torch.dtype] = {}

    class DummyTokenizer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, target: torch.Tensor):
            recon = (target * self.weight).to(torch.float16)
            q_loss = self.weight.to(torch.float16) * 0
            return recon, None, q_loss

    def fake_loss(recon: torch.Tensor, target: torch.Tensor, q_loss: torch.Tensor) -> torch.Tensor:
        captured["recon"] = recon.dtype
        captured["target"] = target.dtype
        captured["q_loss"] = q_loss.dtype
        return ((recon - target).abs().mean() + q_loss).to(torch.float32)

    monkeypatch.setattr(tokenizer_trainer, "compute_tokenizer_loss", fake_loss)

    model = DummyTokenizer()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loader = [{"target": torch.rand(2, 1, 32, 384, dtype=torch.float32)}]

    train_one_tokenizer_epoch(
        model=model,
        loader=loader,
        optimizer=optimizer,
        scaler=scaler,
        device=torch.device("cpu"),
    )

    assert captured == {
        "recon": torch.float32,
        "target": torch.float32,
        "q_loss": torch.float32,
    }
