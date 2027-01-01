"""Check objective alignment, initialization and causality without a CUDA dependency."""

import pytest
import torch
import torch.nn.functional as F

from flash_stu import Attention, FlashSTU, FlashSTUConfig
from mini_stu import MiniSTU
from training.dataloader import DistributedDataloader


@pytest.mark.parametrize("split", ["train", "val"])
def test_every_logit_predicts_the_next_token(tmp_path, split):
    from flash_stu.utils.training import next_token_loss

    # Match the int32 .pt training shards, including both row boundaries.
    torch.save(torch.arange(17, dtype=torch.int32), tmp_path / f"{split}.pt")
    inputs, targets = next(DistributedDataloader(2, 8, 0, 1, tmp_path, split))
    torch.manual_seed(7)
    torch.save(torch.randn(8, 2), tmp_path / "phi.pt")
    cfg = FlashSTUConfig(filter_path=str(tmp_path / "phi.pt"), n_embd=16, n_heads=2, n_layers=1, mlp_scale=2, seq_len=8,
                         num_eigh=2, vocab_size=32, use_attn=False, use_flash_fft=False,
                         torch_dtype=torch.float32)
    model = FlashSTU(cfg)
    model.train(split == "train")
    logits = model(inputs, use_cache=False).logits
    expected = F.cross_entropy(logits.flatten(0, 1), torch.arange(1, 17))
    actual = next_token_loss(model, inputs, targets)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert model.tok_emb.weight.grad.norm() > 0
    # The public HF API still accepts unshifted labels.
    hf = model(inputs, labels=inputs.long(), use_cache=False)
    torch.testing.assert_close(hf.loss, F.cross_entropy(logits[:, :-1].flatten(0, 1), targets[:, :-1].flatten()))
    assert not torch.isclose(actual, model(inputs, labels=targets, use_cache=False).loss)


def test_hybrid_initialization_is_local(monkeypatch):
    # Use the real attention projections, without invoking the CUDA-only forward.
    torch.manual_seed(13)
    monkeypatch.setattr("flash_stu.model.get_spectral_filters", lambda *a, **kw: torch.zeros(8, 2))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(Attention, "_get_alibi_slopes", lambda self, n: torch.zeros(n))
    cfg = FlashSTUConfig(n_embd=64, n_heads=4, n_layers=26, mlp_scale=2, seq_len=8,
                         num_eigh=2, vocab_size=128, use_attn=True, use_flash_fft=False,
                         torch_dtype=torch.float32)
    model = FlashSTU(cfg)
    base = cfg.n_embd ** -0.5
    assert model.std == base
    assert model.tok_emb.weight is model.lm_head.weight
    assert model.tok_emb.weight.std().item() == pytest.approx(base, rel=0.08)
    for layer in model.layers:
        assert layer.mlp.up_proj.weight.std().item() == pytest.approx(base, rel=0.08)
        if hasattr(layer, "attn"):
            expected = base / (2 * cfg.n_layers) ** 0.5
            assert layer.attn.c_proj.weight.std().item() == pytest.approx(expected, rel=0.08)


class ReferenceFFT(torch.nn.Module):
    """FlashFFTConv's FFT size is the constructor argument, not twice that size."""

    def __init__(self, n, dtype):
        super().__init__()
        self.n = n
        self.dtype = dtype

    def forward(self, x, k):
        assert x.dtype == self.dtype and k.dtype == torch.float32
        assert x.shape[1:] == k.shape
        xf = torch.fft.rfft(x.float(), n=self.n)
        kf = torch.fft.rfft(k, n=self.n)
        return torch.fft.irfft(xf * kf, n=self.n)[..., :x.size(-1)].to(x.dtype)


@pytest.mark.parametrize("flash", [False, True])
@pytest.mark.parametrize("hankel_l", [False, True])
@pytest.mark.parametrize("length", [256, 257])
def test_mini_causal_prefix_and_backward(monkeypatch, flash, hankel_l, length):
    monkeypatch.setattr("mini_stu.stu.flash_fft_available", True)
    monkeypatch.setattr("mini_stu.stu.FlashFFTConv", ReferenceFFT, raising=False)
    phi = torch.zeros(length, 2)
    phi[0, 0] = 1
    phi[1, 1] = 1
    phi[-1, 1] = 1
    model = MiniSTU(length, 2, 2, 2, use_hankel_L=hankel_l,
                    precomputed_filters=phi, use_flash_fft=flash)
    with torch.no_grad():
        model.M_phi_plus.copy_(torch.eye(2).expand(2, -1, -1))
        if not hankel_l:
            model.M_phi_minus.fill_(0.25)
    x = torch.zeros(2, length, 2)
    x[0, 0, 0], x[1, 2, 1] = 1, 2
    x.requires_grad_()
    out = model(x)
    changed = x.detach().clone()
    changed[:, -1] = 10
    torch.testing.assert_close(model(changed)[:, :-1], out[:, :-1], atol=1e-5, rtol=0)
    for n in (1, 3, 127, length - 1):
        torch.testing.assert_close(model(x[:, :n]), out[:, :n], atol=1e-5, rtol=0)
    out[:, :3].sum().backward()
    assert x.grad[:, :3].abs().max() > 0
    assert x.grad[:, 3:].abs().max() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and FlashFFTConv")
def test_mini_cuda_matches_causal_reference():
    pytest.importorskip("flashfftconv")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("requires bf16 support")
    torch.manual_seed(11)
    phi = torch.randn(512, 4) * 0.03
    model = MiniSTU(512, 4, 8, 4, precomputed_filters=phi, device="cuda", use_flash_fft=True)
    reference = MiniSTU(512, 4, 8, 4, precomputed_filters=phi, device="cuda", use_flash_fft=False)
    assert model.flash_fft is not None
    with torch.no_grad():
        reference.M_phi_plus.copy_(model.M_phi_plus)
        reference.M_phi_minus.copy_(model.M_phi_minus)
    x = torch.randn(2, 512, 8, device="cuda", dtype=torch.bfloat16).float()
    for n in (103, 512):
        torch.testing.assert_close(model(x[:, :n]), reference(x[:, :n]), atol=0.05, rtol=0.05)
