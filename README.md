# Active Learning for Data-Driven Surrogates of Parametric PDEs

A research framework for studying **adaptive (active) sampling** strategies in the
training of data-driven surrogate models of parametric PDEs. The motivation is
practical: each training sample requires a full PDE solve, so the choice of *where in
parameter space to sample next* dominates the data-acquisition budget and, ultimately,
the surrogate's generalization properties.

The codebase is designed around three modular extension points — **PDE solver**,
**surrogate model**, and **adaptive sampling scheme** — wired together by a common
training, dataset-generation, and evaluation pipeline. Each extension point is
documented with an interface contract (see the in-tree READMEs) so that new components
plug into the shared loop without modifying it.

> This repository contains the framework infrastructure and baseline components. The
> adaptive-sampling methods studied in the accompanying paper will be released in a
> separate repository upon publication.

## Currently implemented

- **PDEs** ([src/dataset_generation/PDEs/](src/dataset_generation/PDEs/)):
  1D Burgers, 1D diffusion.
- **Surrogates** ([src/common_training/models/](src/common_training/models/)):
  - **FNO** — Fourier Neural Operator ([Li et al., 2020](https://doi.org/10.48550/arXiv.2010.08895)).
  - **AE-NODE** — autoencoder + neural ODE in the latent space
    ([Longhi et al., 2026](https://doi.org/10.1016/j.cma.2025.118394)).
- **Sampling schemes**
  ([src/common_training/adaptive_sampling_schemes/](src/common_training/adaptive_sampling_schemes/)):
  random baseline. Error-, diversity-, and Jacobian-based schemes are under
  development and will be released alongside the accompanying paper.

## Training pipeline

All surrogates share an **autoregressive time-stepping curriculum**: the prediction
window grows in stages controlled by `time_windows`, `batch_sizes`, and
`waiting_epochs_before_new_dataset_creation` in
[configs/config_training.yaml](configs/config_training.yaml). Adaptive sampling, when
enabled, alternates retraining cycles with PDE solves at parameter points selected by
the chosen scheme; checkpoints and HDF5 datasets are organized per scheme so different
strategies can be run side by side without cross-contamination.

The figures below show the training (blue) and validation (red) parameter-space coverage
on 1D Burgers at three adaptive-sampling iterations (with a gradient based scheme that will be released when the paper is ready):

<p align="center">
  <img src="assets/adaptive_iter_0.png"  width="32%" alt="Adaptive sampling iteration 0"/>
  <img src="assets/adaptive_iter_5.png"  width="32%" alt="Adaptive sampling iteration 5"/>
  <img src="assets/adaptive_iter_19.png" width="32%" alt="Adaptive sampling iteration 19"/>
</p>

<p align="center"><sub>Iteration 0  &nbsp;·&nbsp; Iteration 5 &nbsp;·&nbsp; Iteration 19</sub></p>

## Getting started

```bash
pip install -r requirements.txt
```

The bundled configs are wired to a self-contained demo — **FNO** + **Random-based sampling** on **1D Burgers** — that runs end-to-end from a fresh clone, writing
datasets to `data/` and checkpoints to `saved_logs/` (both gitignored). From the
repository root:

```bash
# 1. Train (also generates the initial training + validation datasets on first run)
python -m src.common_training.main

# 2. Generate a held-out testing dataset. Set
#       purpose_of_data: 'testing'
#    in configs/configs_datasets/config_dataset_general.yaml, then:
python -m src.dataset_generation.main

# 3. Evaluate a trained checkpoint on the testing dataset
python -m src.common_testing.main
```

`src.dataset_generation.main` can also be invoked on its own (independently of
training) to pre-generate any of the training / validation / testing datasets — set
`purpose_of_data` in [configs/configs_datasets/config_dataset_general.yaml](configs/configs_datasets/config_dataset_general.yaml)
to select which one.

To switch PDE, surrogate, or sampling scheme, edit
[configs/config_training.yaml](configs/config_training.yaml),
[configs/config_general_sampling.yaml](configs/config_general_sampling.yaml), and the
corresponding files under [configs/configs_datasets/](configs/configs_datasets/),
[configs/configs_models/](configs/configs_models/), and
[configs/configs_sampling_schemes/](configs/configs_sampling_schemes/). Both training
and testing auto-fall-back to CPU when CUDA is unavailable.

## Extending the framework

Adding a component requires implementing one class against a documented interface:

- **New PDE** — [src/dataset_generation/PDEs/README.md](src/dataset_generation/PDEs/README.md)
- **New surrogate** — [src/common_training/models/README.md](src/common_training/models/README.md)
- **New sampling scheme** — [src/common_training/adaptive_sampling_schemes/README.md](src/common_training/adaptive_sampling_schemes/README.md)

## Status

Work in progress. The PDE / surrogate / pipeline infrastructure is stable; the
adaptive-sampling methodology is the subject of an upcoming paper and will be released
once published.

## Contact

Alessandro Longhi — [a.longhi@tudelft.nl](mailto:a.longhi@tudelft.nl)
