# PathLoss Terrain Prediction

Repository for the research in potential model architectures for pathloss prediction from terrain images.

## Features
- Data preprocessing
- Model training
- Hyperparameter optimization with Optuna
- Evaluation and postprocessing utilities
- Modular, configurable pipeline

## Project Structure
```
RadioNet/
├── data/                # Input and output data folders
│   ├── PL_unwrap_orig/  # Unwrapped input images
│   ├── PL_wrap_orig/    # Wrapped target images
│   ├── PL_wrap_pred/    # Model predictions
│   └── ...
├── output/              # Model checkpoints and metrics
├── src/
│   └── python/          # Main source code
│       ├── config.py
│       ├── train.py
│       ├── evaluate.py
│       ├── preprocess.py
│       ├── postprocess.py
│       ├── data/
│       └── models/
├── requirements.txt     # Python dependencies
├── default_config.json  # Main configuration file
└── README.md            # Project documentation
```

## Setup
1. **Clone the repository**
2. **Install dependencies**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Configure the project**:
   - Edit `default_config.json` to set data paths, model parameters, and training options.

## Usage
### Preprocessing
Preprocessing is run automatically before training (unless skipped in config):
- Unwraps images
- Saves processed tensors and images

### Training
To train the optimized unwrapped TransUNet recipe:
```bash
python src/python/train.py --config configs/transunet-r50-rt.json
```

Training writes the best inference weights to `training.model_out` and a full
epoch checkpoint to `training.checkpoint_path`. Re-running the same command
restores the model, optimizer, scheduler, AMP scaler, epoch, and best validation
loss. Use `--from_scratch` only when an intentional restart is required.

To train the geometry-aware axial Polar Mamba, install Linux CUDA wheels for
the versions in `requirements-mamba.txt` that match the active Python, PyTorch,
CUDA, and C++ ABI, then run:
```bash
python src/python/train.py --config configs/polar-mamba-final.json
```

Polar Mamba processes angular rings with wrapped bidirectional scans and radial
rays with non-periodic bidirectional scans. It uses the same radial, periodic
gradient, differentiable Cartesian, masked, and distillation losses as the
compact Polar TransUNet.

To run the resumable equal-budget polar module experiment matrix:
```bash
python src/python/run_polar_hybrid_experiments.py \
  --config configs/polar-hybrid-experiments.json
```

The experiment compares residual and PMNet-style dilated encoders, Polar ASPP,
a transformer bottleneck, and axial Mamba while keeping the polar decoder,
loss, data subset, and optimizer budget fixed. Design rationale and the complete
matrix are documented in `docs/polar-hybrid-architecture-study.md`.

Before the full run, use the resumable low-cost architecture warm-up:
```bash
python src/python/tune_transunet.py --config configs/transunet-warmup.json
```

The warm-up uses a deterministic subset, short trials, Hyperband pruning, and a
parameter-count penalty. Its SQLite study and per-trial checkpoints are stored
under `output/transunet-warmup`; the selected full-training configuration is
written to `output/transunet-warmup/best_config.json`.

### Evaluation
To evaluate a trained model:
```bash
python src/python/evaluate.py
```
- Loads the best model and computes metrics on the validation set.

## Configuration
All settings are managed in `default_config.json` using subkeys for logical grouping. Example:
```json
{
  "data": {
    "input_dir": "./data/ter_unwrap",
    "target_dir": "./data/PL_unwrap_orig",
    ...
  },
  "model": {
    "name": "transunet-r50",
    "params": {
      "hidden_size": 512,
      "num_layers": 8,
      "num_heads": 8
    }
  },
  "training": {
    "batch_size": 8,
    "epochs": 150,
    "model_out": "./output/best_model.pth",
    "checkpoint_path": "./output/last.pt",
    "precision": "amp_fp16"
  },
  "output": {
    "metrics_out": "./output/metrics.txt"
  }
}
```

## Extending
- Add new models in `src/python/models/` and update `get_model` in `models/__init__.py`.
- Add new preprocessing or postprocessing steps as needed.
