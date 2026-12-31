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
        prefix = model(ids[:, :3], use_cache=True)
        step = model(ids[:, 3:4], past_key_values=prefix.past_key_values, use_cache=True)
        full = model(ids[:, :4], use_cache=False)
        torch.testing.assert_close(step.logits[:, -1], full.logits[:, -1])
        config.d_in_tile = 3
        tiled = model(ids[:, :4], use_cache=False)
        torch.testing.assert_close(tiled.logits, full.logits)
