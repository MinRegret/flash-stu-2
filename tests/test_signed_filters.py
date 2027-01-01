"""Regression coverage for projected positive and negative spectral filters."""

import json

import pytest
import torch
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

from flash_stu import FlashSTU, FlashSTUConfig, STU
from training.distributed import filter_mode_for_run, find_checkpoint, load_checkpoint, save_checkpoint


def config(dtype=torch.float32, **kwargs):
    return FlashSTUConfig(
        n_embd=4, n_layers=1, n_heads=1, seq_len=8, num_eigh=5,
        vocab_size=16, mlp_scale=2, use_attn=False, use_flash_fft=False,
        torch_dtype=dtype, **kwargs,
    )


def cpu_flash(inputs, kernels):
    assert inputs.dtype == torch.bfloat16
    response = torch.fft.rfft(inputs.float(), n=16) * torch.fft.rfft(kernels, n=16)
    return torch.fft.irfft(response, n=16)[..., :inputs.size(-1)]


@pytest.mark.parametrize("mode", ["independent", "split", "legacy"])
@pytest.mark.parametrize("flash", [False, True])
def test_odd_lags_and_tiling(mode, flash):
    phi = torch.arange(40).view(8, 5).float()
    layer = STU(config(filter_mode=mode), phi, 16)
    if flash:
        layer.flash_fft = cpu_flash
        layer.flash_sgn = torch.tensor([[[1, -1] * 4]])
    with torch.no_grad():
        layer.M_inputs.copy_(torch.eye(4))
        layer.M_filters.fill_(1)
        if mode != "legacy":
            layer.M_filters_minus.fill_(0.5)
    total = sum(w.numel() for w in layer.parameters())
    assert total == 4 * 4 + (10 if mode == "independent" else 5) * 4

    x = torch.zeros(1, 7, 4)
    x[:, 0] = 1
    plus = phi[:, -3:] if mode == "split" else phi
    minus = phi[:, -2:] if mode == "split" else phi
    expected = plus.sum(1) + (-1) ** torch.arange(8) * minus.sum(1) * (1 if mode == "legacy" else 0.5)
    for tile in (None, 3):
        layer.config.d_out_tile = tile
        y = layer(x)
        torch.testing.assert_close(y, expected[:7].view(1, 7, 1).expand_as(y))
    if mode != "legacy":
        assert y[:, 1::2].abs().min() > 0
        y[:, 1::2].sum().backward()
        assert layer.M_filters.grad.min() > 0 and layer.M_filters_minus.grad.max() < 0


def test_strict_upgrade_preserves_predictions_and_separates_storage():
    torch.manual_seed(15)
    phi, x = torch.randn(8, 5), torch.randn(2, 8, 4)
    old = STU(config(filter_mode="legacy"), phi, 16)
    current = STU(config(), phi, 16)
    current.load_state_dict(old.state_dict(), strict=True, assign=True)
    torch.testing.assert_close(current(x), old(x))
    assert current.M_filters.data_ptr() != current.M_filters_minus.data_ptr()
    current(x)[:, 1].sum().backward()
    assert not torch.equal(current.M_filters.grad, current.M_filters_minus.grad)
    damaged = current.state_dict()
    del damaged["M_filters_minus"]
    with pytest.raises(RuntimeError, match="M_filters_minus"):
        current.load_state_dict(damaged, strict=True)


def test_single_branch_and_invalid_modes():
    phi = torch.randn(8, 5)
    for mode in ("independent", "split", "legacy"):
        layer = STU(config(filter_mode=mode, use_hankel_L=True), phi, 16)
        assert set(layer.state_dict()) == {"M_inputs", "M_filters"}
        assert layer.M_filters.size(0) == 5
        full = STU(config(filter_mode=mode, use_approx=False), phi, 16)
        assert set(full.state_dict()) == {"M_phi_plus", "M_phi_minus"}
    with pytest.raises(ValueError, match="filter_mode"):
        STU(config(filter_mode="unknown"), phi, 16)
    cfg = config(filter_mode="split")
    cfg.num_eigh = 1
    with pytest.raises(ValueError, match="at least two"):
        STU(cfg, phi[:, :1], 16)


@pytest.mark.parametrize("mode", ["independent", "split", "legacy"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hf_roundtrip_with_tied_embeddings(tmp_path, mode, dtype):
    path = tmp_path / "phi.pt"
    torch.save(torch.randn(8, 5), path)
    model = FlashSTU(config(dtype=dtype, filter_mode=mode, filter_path=str(path)))
    model.save_pretrained(tmp_path)
    if mode == "legacy":
        # A config serialized before filter_mode existed.
        file = tmp_path / "config.json"
        raw = json.loads(file.read_text())
        del raw["filter_mode"]
        file.write_text(json.dumps(raw))
    loaded = FlashSTU.from_pretrained(tmp_path)
    assert loaded.config.filter_mode == mode
    assert loaded.tok_emb.weight is loaded.lm_head.weight
    assert loaded.get_num_params() == sum(w.numel() for w in model.parameters())
    ids = torch.arange(8)[None]
    torch.testing.assert_close(loaded(ids).logits, model(ids).logits)


@pytest.mark.parametrize("mode", ["independent", "split", "legacy"])
def test_resume_keeps_optimizer_layout(tmp_path, mode):
    torch.manual_seed(19)
    path = tmp_path / "phi.pt"
    torch.save(torch.randn(8, 5), path)
    assert filter_mode_for_run({}, None) == "independent"
    assert filter_mode_for_run({"filter_mode": mode}, None) == mode

    def build(selected):
        model = FlashSTU(config(filter_mode=selected, filter_path=str(path)))
        return model, torch.optim.AdamW(model.parameters(), lr=0.01)

    def train(model, optimizer):
        optimizer.zero_grad()
        logits = model(torch.arange(8)[None]).logits
        logits.square().mean().backward()
        optimizer.step()

    source, opt = build(mode)
    train(source, opt)
    weights, moments = get_state_dict(
        source, opt, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
    )
    if mode == "legacy":
        del source.config.filter_mode
    save_checkpoint(weights, moments, source.config, 12, 1.23, tmp_path)
    paths = find_checkpoint(tmp_path)
    if mode == "legacy":
        # Simulate an untagged safetensors file written by the original trainer.
        save_file({k: v.clone() for k, v in weights.items()}, paths[0])
    selected = filter_mode_for_run({}, paths)
    assert selected == mode
    restored, opt2 = build(selected)
    with torch.serialization.safe_globals([type(source.config)]):
        _, _, step, loss = load_checkpoint(*paths, restored, opt2, "cpu")
    assert (step, loss) == (12, 1.23)
    train(source, opt)
    train(restored, opt2)
    torch.testing.assert_close(restored.state_dict(), source.state_dict(), rtol=0, atol=0)
