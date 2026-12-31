import pytest
import torch

from flash_stu import FlashSTU, FlashSTUConfig


@pytest.mark.parametrize("hankel_l", [True, False])
def test_stu_paths(tmp_path, hankel_l):
    torch.manual_seed(123)
    path = tmp_path / "phi.pt"
    torch.save(torch.randn(8, 2), path)
    config = FlashSTUConfig(n_embd=8, n_layers=1, n_heads=2, seq_len=8,
                            num_eigh=2, mlp_scale=2, vocab_size=20, use_attn=False,
                            use_flash_fft=False, filter_path=str(path),
                            torch_dtype=torch.float32, use_hankel_L=hankel_l)
    model = FlashSTU(config)
    for param in model.parameters():
        if param.ndim == 2:
            torch.nn.init.normal_(param, std=.3)
    ids = torch.arange(8).view(1, -1)
    out = model(ids, labels=ids, output_hidden_states=True)
    assert out.hidden_states[0] is not out.hidden_states[1]
    out.loss.backward()
    assert torch.isfinite(model.tok_emb.weight.grad).all()
    model.eval()
    with torch.no_grad():
        first = model(ids[:, :1], use_cache=False)
        torch.testing.assert_close(first.logits, out.logits[:, :1])
        prompt = ids[:, :3]
        generated = model.generate(prompt, max_length=11, use_cache=True, do_sample=False)
        reference = model.generate(prompt, max_length=11, use_cache=False, do_sample=False)
        torch.testing.assert_close(generated, reference)
        prefix = model(prompt, use_cache=True)
        step = model(ids[:, 3:4], past_key_values=prefix.past_key_values, use_cache=True)
        full = model(ids[:, :4], use_cache=False)
        torch.testing.assert_close(step.logits[:, -1], full.logits[:, -1])
        config.d_in_tile = 3
        tiled = model(ids[:, :4], use_cache=False)
        torch.testing.assert_close(tiled.logits, full.logits)


@pytest.mark.parametrize("use_cache", [False, True])
def test_attention_residuals_preserve_inputs(monkeypatch, use_cache):
    from flash_stu.layers import attention_layer

    # Isolate the residual paths without requiring the CUDA-only attention kernel.
    class AttentionStub(torch.nn.Module):
        def forward(self, x, past_key_value=None, use_cache=False):
            return (x, (x, x)) if use_cache else x

    monkeypatch.setattr(attention_layer, "Attention", lambda config: AttentionStub())
    cfg = FlashSTUConfig(n_embd=8, n_heads=2, mlp_scale=2, torch_dtype=torch.float32)
    layer = attention_layer.AttentionLayer(cfg)
    x = torch.randn(1, 3, 8, requires_grad=True)
    hidden = x.clone()
    out = layer(hidden, use_cache=use_cache)
    if use_cache:
        out, _ = out
    out.square().mean().backward()
    torch.testing.assert_close(hidden, x)
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("approx", [True, False])
@pytest.mark.parametrize("both", [True, False])
def test_short_flash_convolution(approx, both):
    from flash_stu.utils.stu_utils import convolve, flash_convolve

    def cpu_conv(inputs, kernels):
        # Exercise the FlashFFT adapter using a per-channel causal convolution.
        assert inputs.size(-1) == kernels.size(-1)
        return torch.fft.irfft(
            torch.fft.rfft(inputs.float(), n=16) * torch.fft.rfft(kernels, n=16), n=16
        )[..., :inputs.size(-1)]

    u = torch.arange(6, dtype=torch.float32).view(1, 3, 2)
    v = torch.arange(16, dtype=torch.float32).view(8, 2)
    sgn = torch.tensor([[[1, -1] * 4]])
    actual = flash_convolve(u, v, cpu_conv, approx, both, sgn)
    expected = convolve(u, v, 16, approx, both)
    torch.testing.assert_close(actual, expected)
