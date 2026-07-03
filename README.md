# Hybrid-Order Solver for Sparse Diffusion Acceleration

Official code release for the ICME 2026 submission **"Hybrid-Order Solver for Sparse Diffusion Acceleration"**.

This repository is a minimal research artifact built on top of [Chipmunk](https://github.com/sandyresearch/chipmunk) and the official FLUX example code. The implementation targets the paper's main setting:

- Model: FLUX.1-dev
- Sparse backend: Chipmunk sparse attention / MLP
- Sampling: 50 steps
- Dense schedule: every 5 steps
- Dense steps: Heun / DPM-Solver++ Order-2
- Sparse steps: Euler / DPM-Solver++ Order-1

## Method

Sparse diffusion acceleration alternates between dense steps and sparse steps. Existing sparse acceleration methods usually apply the same first-order solver everywhere. Our paper identifies this **solver-sparsity mismatch** and uses a precision-aware solver:

- Full-attention dense steps use Order-2 updates to exploit accurate gradients.
- Sparse steps use Order-1 updates to avoid amplifying sparse approximation error.

The main implementation lives in:

- `examples/flux/src/flux/adaptive_solver.py`
- `examples/flux/src/flux/sampling.py`
- `examples/flux/src/flux/cli.py`
- `src/chipmunk/modules/attn.py`
- `src/chipmunk/util/layer_counter.py`

## Installation

```bash
git clone <your-repo-url> hybrid-order-solver
cd hybrid-order-solver

conda create -n hybrid-order python=3.11 -y
conda activate hybrid-order

pip install -e . --no-build-isolation
cd examples/flux
pip install -e .
```

The CUDA kernels require the same environment assumptions as Chipmunk. Hopper/H200 is recommended for reproducing the reported speedups. FLUX.1-dev weights are downloaded from Hugging Face or read from the `FLUX_DEV` and `AE` environment variables.

## Quick Start

Run the paper's Hybrid-Order configuration:

```bash
cd examples/flux
python -m flux.cli \
  --name flux-dev \
  --width 1024 \
  --height 1024 \
  --num_steps 50 \
  --guidance 3.5 \
  --prompt "a cat sitting by the window" \
  --chipmunk_config configs/icme2026_hybrid_order.yml \
  --use_adaptive_solver true
```

## Reproducing Paper Configurations

Dense FLUX reference:

```bash
python -m flux.cli --name flux-dev --num_steps 50 \
  --chipmunk_config configs/icme2026_dense_flux.yml
```

Chipmunk + Euler baseline:

```bash
python -m flux.cli --name flux-dev --num_steps 50 \
  --chipmunk_config configs/icme2026_chipmunk_euler.yml
```

Ours, Hybrid-Order Solver:

```bash
python -m flux.cli --name flux-dev --num_steps 50 \
  --chipmunk_config configs/icme2026_hybrid_order.yml \
  --use_adaptive_solver true
```

## Evaluation

The paper evaluates 2,000 MS-COCO 2017 validation prompts with CLIP Score, MSE, and PSNR against a dense FLUX reference.

Representative scripts are included under `examples/flux/`:

- `run_paper_experiments.py`
- `evaluate_paper_experiments.py`
- `evaluate_mscoco_10k.py`
- `evaluate_all_metrics.py`

Install optional evaluation dependencies:

```bash
cd examples/flux
bash install_evaluation_deps.sh
```

## Expected Main Result

| Method                | Speedup | CLIP Score ↑ |
| --------------------- | ------: | -----------: |
| FLUX.1-dev (Dense)    |   1.00x |        31.07 |
| ToCa                  |   1.51x |        31.21 |
| TeaCache              |   2.23x |        31.37 |
| Chipmunk + Step Cache |   2.25x |        31.43 |
| Ours (Hybrid)         |   2.06x |        31.63 |

Hardware, CUDA version, model cache location, and Hugging Face access can affect absolute latency.

## Citation

```bibtex
@inproceedings{lin2026hybridorder,
  title={Hybrid-Order Solver for Sparse Diffusion Acceleration},
  author={Lin, Jiahao and Liu, Ying},
  booktitle={IEEE International Conference on Multimedia and Expo},
  year={2026}
}
```

## Acknowledgement

This code release builds on Chipmunk and FLUX. Please follow the original licenses in `LICENSE`, `examples/flux/LICENSE`, and `examples/flux/model_licenses/`.
