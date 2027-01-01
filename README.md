# ⚡️ Flash STU ⚡️

<div align="center">
  <img src="docs/flash-stu.webp" alt="Flash STU Logo" width="720">
</div>

## Table of Contents
1. [Introduction](#introduction)
2. [Features](#features)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Usage Examples](#usage-examples)
6. [MiniSTU](#ministu)
7. [Configuration](#configuration)
8. [Training](#training)
9. [Contributing](#contributing)
10. [License](#license)
11. [Acknowledgments](#acknowledgments)

## Introduction

This repository complements the [Flash STU: Fast Spectral Transform Units](https://arxiv.org/abs/2409.10489) paper and contains an optimized, open-source PyTorch implementation of the Spectral Transform Unit (STU) as proposed in [*Spectral State Space Models*](https://arxiv.org/abs/2312.06837) by Agarwal et al. (2024).

Flash STU is a hybrid architecture that interleaves spectral state space model layers with sliding window attention, enabling scalability to billions of parameters for language modeling while maintaining near-linear time complexity. The STU module is a fast and flexible building block that can be adapted into a wide range of neural network architectures, especially those that aim to solve tasks with long-range dependencies.

## Features

- ⚡️ **Hybrid Architecture**: Interleaves STU and sliding window attention layers
- 🚀 **Fast Convolutions**: Optimized spectral convolutions using [Flash FFT](https://github.com/HazyResearch/flash-fft-conv)
- 💨 **Efficient Attention**: Sliding window attention using [Flash Attention 2](https://github.com/Dao-AILab/flash-attention)
- 🔧 **HuggingFace Compatible**: Fully compatible with HuggingFace `transformers` API
- 🎯 **Advanced Features**: 
  - Attention layers cache keys and values. STU layers cache their inputs and recompute the convolution over the current prefix.
  - Gradient checkpointing
  - STU MLP sandwiching
  - Memory-efficient tiling
- 🌐 **Distributed Training**: Support for [DDP](https://pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) and [FSDP](https://pytorch.org/docs/stable/fsdp.html)
- 📦 **Flexible Building Blocks**: Use standalone `FlashSTUBlock` in your own architectures

## Installation

> **Note**: CUDA is required to run code from this repository.

This project uses [uv](https://docs.astral.sh/uv/) for fast, reproducible dependency management.

### Prerequisites
- Python 3.12+
- CUDA 12.4+
- [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)

### Quick Setup (Recommended)

```bash
git clone https://github.com/MinRegret/flash-stu-2.git
cd flash-stu-2
uv sync
```

This creates a `.venv/`, installs all dependencies (including PyTorch with CUDA support), and generates a lockfile for reproducibility.

### Optional: Flash Attention and Flash FFT Conv

For maximum performance, install the optional CUDA-accelerated kernels:

```bash
# Flash Attention (prebuilt wheel, installs quickly)
uv pip install flash-attn

# Flash FFT Conv (requires CUDA at build time — run on a GPU node)
uv pip install git+https://github.com/HazyResearch/flash-fft-conv.git#subdirectory=csrc/flashfftconv --no-build-isolation
uv pip install git+https://github.com/HazyResearch/flash-fft-conv.git
```

### Using pip (Alternative)

If you prefer pip over uv:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

### Install from Source

```bash
uv pip install git+https://github.com/MinRegret/flash-stu-2.git
```

> **Note**: Installing from source will only install the core dependencies. For full performance, manually install Flash Attention and Flash FFT Conv as shown above.

## Quick Start

```python
import torch
from flash_stu import FlashSTU, FlashSTUConfig

# Create configuration
config = FlashSTUConfig(
    n_embd=512,
    n_layers=12,
    n_heads=8,
    seq_len=2048,
    vocab_size=50257,
)

# Initialize model (spectral filters computed automatically)
model = FlashSTU(config).cuda()

# Forward pass (HuggingFace compatible)
input_ids = torch.randint(0, config.vocab_size, (2, 128)).cuda()
outputs = model(input_ids=input_ids)

# Generate text
generated = model.generate(
    input_ids=input_ids[:, :10],
    max_length=50,
    temperature=0.8,
    top_k=40,
)
```

## Usage Examples

### 1. Basic Language Modeling

```python
from flash_stu import FlashSTU, FlashSTUConfig

# Configure model
config = FlashSTUConfig(
    n_embd=768,
    n_layers=12,
    n_heads=12,
    seq_len=2048,
    vocab_size=50257,
    window_size=512,  # Sliding window size
    num_eigh=24,      # Number of spectral filters
)

# Create model
model = FlashSTU(config).cuda()

# Training loop
input_ids = torch.randint(0, config.vocab_size, (4, 512)).cuda()
labels = input_ids.clone()

outputs = model(input_ids=input_ids, labels=labels)
loss = outputs['loss']
loss.backward()
```

### 2. Using Standalone STU Block

```python
from flash_stu import FlashSTUBlock

# Create standalone STU block
stu_block = FlashSTUBlock(
    d_model=512,
    sequence_length=2048,
    num_filters=24,
    use_attention=False,  # Pure STU, no attention
).cuda()

# Use in your own architecture
x = torch.randn(2, 2048, 512).cuda()
output = stu_block(x)
```

### 3. Alternating STU and Attention Layers

```python
from flash_stu import FlashSTUBlock
import torch.nn as nn

class HybridModel(nn.Module):
    def __init__(self, d_model=512, n_layers=12):
        super().__init__()
        self.layers = nn.ModuleList([
            FlashSTUBlock(
                d_model=d_model,
                sequence_length=2048,
                num_filters=24,
                use_attention=(i % 2 == 1),  # Alternate STU and Attention
            )
            for i in range(n_layers)
        ])
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x, use_cache=False)
        return x
```

### 4. STU with MLP Sandwiching

```python
# Enable sandwiching for better expressiveness
config = FlashSTUConfig(
    n_embd=512,
    n_layers=12,
    stu_enable_mlp_sandwich=True,
    stu_mlp_hidden_size=2048,  # Sandwich MLP hidden size
)

model = FlashSTU(config).cuda()
```

### 5. Save and Load Model

```python
# Save model
model.save_pretrained("./my_flash_stu_model")

# Load model
from flash_stu import FlashSTU
model = FlashSTU.from_pretrained("./my_flash_stu_model").cuda()

# Generate
input_ids = torch.randint(0, config.vocab_size, (1, 10)).cuda()
output = model.generate(input_ids, max_length=100)
```

### 6. Memory-Efficient Tiling

Tiling splits the projected output channels. Each tile uses all input channels, so it preserves the dense projection. If both tile sizes are set, the smaller one determines the width.

```python
# Use tiling for large models with limited memory
config = FlashSTUConfig(
    n_embd=2048,
    n_layers=24,
    use_approx=True,     # Required for tiling
    d_out_tile=512,      # Tile output dimension
)

model = FlashSTU(config).cuda()
```

## MiniSTU

For research and experimentation with the core spectral filtering innovation, we provide **MiniSTU**: a lightweight, standalone implementation focused on learning linear dynamical systems.

### Features

- 🎯 **Core STU Only**: Pure spectral transform without attention/transformer layers
- 📦 **Minimal Dependencies**: Just PyTorch + NumPy
- 🧪 **LDS Learning**: Built-in utilities for learning dynamical systems
- 📚 **Educational**: Clean, well-documented code for understanding STU

### Quick Example

```python
from mini_stu import MiniSTU, random_LDS, train_stu_on_lds

# Create a random linear dynamical system
lds = random_LDS(state_dim=20, input_dim=10, output_dim=5)

# Train MiniSTU to approximate it
stu, losses = train_stu_on_lds(
    lds,
    seq_len=128,
    num_filters=24,
    num_steps=1000,
)

# Use the trained model
import torch
x = torch.randn(1, 128, 10)
y = stu(x)  # Shape: [1, 128, 5]
```

See [`mini_stu/README.md`](mini_stu/README.md) for complete documentation and [`examples/mini_stu_example.py`](examples/mini_stu_example.py) for a full working example.

## Configuration

### Key Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_embd` | int | 1536 | Embedding/hidden dimension |
| `n_layers` | int | 26 | Total number of layers |
| `n_heads` | int | 8 | Number of attention heads |
| `seq_len` | int | 8192 | Maximum sequence length |
| `window_size` | int/tuple | 1024 | Sliding window size for attention |
| `num_eigh` | int | 24 | Number of spectral filters for STU |
| `vocab_size` | int | 200064 | Vocabulary size |
| `use_hankel_L` | bool | False | Use Hankel-L (single branch) formulation |
| `use_approx` | bool | True | Use approx mode (~50x fewer STU params, recommended) |
| `filter_mode` | str | `independent` | Projection layout for signed approximate STU layers |
| `use_flash_fft` | bool | True | Use Flash FFT for convolutions |
| `stu_enable_mlp_sandwich` | bool | False | Enable MLP sandwiching for STU |
| `torch_dtype` | dtype | bfloat16 | Model parameter dtype |

### Signed filters and checkpoints

For `use_approx=True` and `use_hankel_L=False`, the kernel at lag `l` is
`plus[l] + (-1)**l * minus[l]`. Using identical projections cancels every
odd lag, including the previous token. Record the `filter_mode` in each
comparison. Set it on the model config or in the training JSON.

| Mode | Filter projection | Budget for K filters and D channels |
| --- | --- | --- |
| `independent` (new runs) | Learn both signs over the complete bank | 2KD |
| `split` | Use the last ceil(K/2) columns for plus and last floor(K/2) for minus | KD |
| `legacy` | Tie both signs to reproduce the old behavior | KD |

The input projection is shared in all modes. Split requires K ≥ 2 and
retains the original filter bank on disk. Full STU and single-branch
Hankel-L keep their existing layouts.

Training resumes use the saved mode to preserve optimizer state.
Untagged training checkpoints and older Hugging Face configs use
`legacy`. To start a comparison, use separate empty log directories.
For a weights-only warm start, loading an old PyTorch state dict into
`independent` with `strict=True` copies the original projection into
both signs. This preserves the initial response up to roundoff and
allows the signs to diverge during training. Use a fresh optimizer in
this case. Split has different parameter shapes and needs its own run.

### Example Configurations

**Small Model (125M parameters)**:
```python
config = FlashSTUConfig(
    n_embd=768,
    n_layers=12,
    n_heads=12,
    seq_len=2048,
    num_eigh=24,
)
```

**Medium Model (350M parameters)**:
```python
config = FlashSTUConfig(
    n_embd=1024,
    n_layers=24,
    n_heads=16,
    seq_len=4096,
    num_eigh=32,
)
```

**Large Model (1B+ parameters)**:
```python
config = FlashSTUConfig(
    n_embd=2048,
    n_layers=32,
    n_heads=32,
    seq_len=8192,
    num_eigh=48,
    use_gradient_checkpointing=True,  # Save memory
)
```

## Training

The [pretraining script](training/example.py) uses the loader’s one-token-ahead
targets directly for both training and validation. When calling `FlashSTU` with
`labels=` yourself, pass unshifted token IDs as in the example above.

**Comparing historical runs.** Starting at [02aadd5](https://github.com/MinRegret/flash-stu-2/commit/02aadd5)
and through [9f9745b](https://github.com/MinRegret/flash-stu-2/commit/9f9745b), the example shifted
the loader’s targets twice. Losses from that path measure two-token prediction.
Re-evaluate those checkpoints on a common next-token objective before comparing
them. Start a fresh run in a separate log directory for any training comparison
that depends on the corrected objective or the corrected hybrid initialization.
Loading a checkpoint preserves its learned weights.

MiniSTU’s FlashFFTConv path originally used a circular convolution at
[de88a70](https://github.com/MinRegret/flash-stu-2/commit/de88a70).
For experiments that used it, recheck causality with the corrected linear
convolution. The separate LDS backend does not use this kernel.

If your compute cluster does not have internet access, you will need to pre-download the entire dataset before running the example training script.

To download the dataset, run:
```bash
cd training
python data.py
```

> **Note**: The FineWeb-Edu 10B-token sample is a relatively large dataset. It can be swapped out for something smaller, e.g. [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (476.6M tokens).

To begin training, make sure you are in the `training` directory and run the following command in your terminal:

```bash
torchrun example.py
```

If you are in a compute cluster that uses Slurm and [environment modules](https://modules.readthedocs.io/en/latest/index.html), you can submit a job using the following command:
```bash
sbatch job.slurm
```

Model configurations can be adjusted as needed in [`config.json`](training/config.json). Be sure to adjust the configurations of the [Slurm job](training/job.slurm) based on your cluster's constraints.

> **Note**: PyTorch's `torch.compile` currently does not have great support for distributed wrapper modules like DDP or FSDP. If you encounter errors during training, try disabling `torch.compile`. For more information on `torch.compile`, see this [informal manual](https://docs.google.com/document/d/1y5CRfMLdwEoF1nTk9q8qEu1mgMUuUtvhklPKJ2emLU8/edit#heading=h.ivdr7fmrbeab).

## Contributing

Contributions are welcomed! Writing performant distributed code is always tricky. We welcome contributors to:

- Submit pull requests
- Report issues
- Help improve the project overall

## License

Apache 2.0 License

You can freely use, modify, and distribute the software, **even in proprietary products**, as long as you:
- Include proper attribution
- Include a copy of the license
- Mention any changes made

It also provides an express grant of patent rights from contributors.

See the [LICENSE](LICENSE) file for more details.

## Acknowledgments

### Flash STU Paper Authors
- Y. Isabel Liu, Windsor Nguyen, Yagiz Devre, Evan Dogariu, Anirudha Majumdar, Elad Hazan

### Flash-STU-2 Implementation Contributors
- Kia Ghods, Hubert Strauss 

### Additional Thanks
Special thanks to (in no particular order):
- Elad Hazan and the authors of the [Spectral State Space Models](https://arxiv.org/abs/2312.06837) paper
- The Flash Attention team
- The Flash FFT team
- The PyTorch team
- Princeton Research Computing and Princeton Language and Intelligence, for supplying compute
- Andrej Karpathy, for his awesome [NanoGPT](https://github.com/karpathy/build-nanogpt) repository

## Citation

If you use this repository, or otherwise find our work valuable, please cite Flash STU:
```bibtex
@article{flashstu,
  title={Flash STU: Fast Spectral Transform Units},
  author={Y. Isabel Liu, Windsor Nguyen, Yagiz Devre, Evan Dogariu, Anirudha Majumdar, Elad Hazan},
  journal={arXiv preprint arXiv:2409.10489},
  year={2024},
  url={https://arxiv.org/abs/2409.10489}
}
```