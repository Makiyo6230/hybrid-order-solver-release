# ICME 2026 FLUX Experiments

This directory contains the FLUX.1-dev experiments for **Hybrid-Order Solver for Sparse Diffusion Acceleration**.

## Main Configurations

- `configs/icme2026_dense_flux.yml`: dense FLUX reference.
- `configs/icme2026_chipmunk_euler.yml`: Chipmunk sparse baseline with Euler updates.
- `configs/icme2026_hybrid_order.yml`: paper method, Order-2 on dense steps and Order-1 on sparse steps.

## Single-Image Smoke Test

```bash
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

## Notes

The paper configuration uses full attention every 5 steps over 50 steps. In the Hybrid setting, full steps use Order-2 updates, and sparse steps use Order-1 updates. This gives 60 total network evaluations: 10 dense steps with two evaluations each, plus 40 sparse steps with one evaluation each.
