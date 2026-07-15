SALSA: Modern Transformer Architecture
=====================================

This repository is based on the official implementation of
[*SALSA: Attacking Lattice Cryptography with Transformers*](https://arxiv.org/abs/2207.04785).
The LWE/RLWE data generation, cryptographic routines, evaluation metrics, beam search, and secret recovery logic are preserved. The modernization is limited to the neural architecture and training framework so experiments remain comparable to the original paper.

Modernization Summary
---------------------

The original asymmetric gated Universal Transformer has been replaced by a fixed stack of contemporary Transformer blocks:

- Pre-RMSNorm Transformer blocks replace post-LayerNorm blocks.
- RMSNorm replaces LayerNorm for lower overhead and stable residual scaling.
- RoPE replaces sinusoidal or learned absolute positional encodings inside attention.
- SwiGLU is the default feed-forward activation, following LLaMA-style gated MLPs.
- GELU and ReLU remain available with `--activation gelu` or `--activation relu`.
- Attention uses `torch.nn.functional.scaled_dot_product_attention` when available, with a fallback implementation.
- PyTorch `AdamW` replaces the custom Adam variants.
- Learning rate scheduling uses linear warmup followed by `CosineAnnealingLR`.
- Mixed precision uses `torch.amp`.
- Gradient checkpointing, gradient clipping, deterministic seeding, dropout controls, and structured logging are supported.

Compatibility
-------------

Existing training commands still work where possible. Obsolete Universal Transformer flags such as `--enc_loops`, `--dec_loops`, `--gated`, `--enc_act`, and `--dec_act` are accepted for compatibility and ignored with warnings. The model now uses one pass through each Transformer block.

The public model API is unchanged: training, evaluation, beam search, and secret recovery still call `encoder("fwd", ...)`, `decoder("fwd", ...)`, `decoder("predict", ...)`, and `decoder.generate_beam(...)`.

Installation
------------

Use Python 3.12+ and PyTorch 2.6+.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate`.

Quickstart
----------

```bash
python train.py
```

To run the modern defaults from YAML:

```bash
python train.py --config configs/modern_salsa.yaml
```

Command-line flags override YAML values:

```bash
python train.py --config configs/modern_salsa.yaml --activation gelu --dropout 0.05
```

Windows Notes
-------------

Windows 11 is supported. The code automatically falls back to CPU if CUDA is unavailable. On Windows, evaluation multiprocessing is disabled by default and DataLoader workers are set to zero to avoid spawn-related failures.

Architecture Files
------------------

Reusable components live under `src/layers/`:

- `rmsnorm.py`
- `rope.py`
- `swiglu.py`
- `attention.py`
- `transformer_block.py`

The modern model entry point is exposed as `src/models/modern_salsa.py`, while the legacy import path remains available through `src/model/transformer.py`.

Logging And Reproducibility
---------------------------

Each experiment saves:

- `params.pkl`
- `config.yaml`
- `reproducibility.json`
- `train.log`
- `metrics.csv`
- `metrics.jsonl`
- TensorBoard logs under `tensorboard/`

The reproducibility metadata includes the git commit hash, random seed, Python version, PyTorch version, CUDA version, and platform details.

Benchmarking
------------

Compare original and modern run directories:

```bash
python benchmarks/compare_runs.py --original path/to/original/run --modern path/to/modern/run
```

The comparison reports validation loss, beam/secret-recovery-related metrics available in the logs, epochs to convergence, training time, and GPU memory.

Migration From Original SALSA
-----------------------------

1. Replace the old conda explicit environment with `pip install -r requirements.txt`.
2. Keep existing LWE and experiment flags unchanged.
3. Remove reliance on loop depth as a model capacity control; use `--n_enc_layers`, `--n_dec_layers`, `--enc_emb_dim`, `--dec_emb_dim`, and `--ffn_hidden_dim` instead.
4. Use `--activation swiglu` for the default modern architecture, or `gelu`/`relu` for ablations.
5. Use `--config configs/modern_salsa.yaml` to make runs reproducible and easy to publish.

Citing Original SALSA
---------------------

```bibtex
@inproceedings{wenger2022salsa,
  title={SALSA: Attacking Lattice Cryptography with Transformers},
  author={Wenger, Emily and Chen, Mingjie and Charton, Fran{\c{c}}ois and Lauter, Kristin},
  booktitle = {Advances in Neural Information Processing Systems},
  volume={36},
  year={2022}
}
```

License
-------

SALSA is licensed as described in `LICENSE`.
