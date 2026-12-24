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
To train a model:
```bash
python src/python/train.py
```
- Model type is selected via `"model.name"` in `default_config.json` (default: `unet`).
- Training, validation, and output paths are all configurable.
- Hyperparameter search with Optuna can be enabled via config.

### Evaluation
To evaluate a trained model:
```bash
python src/python/evaluate.py
```
- Loads the best model and computes metrics on the validation set.

### Field-data visualization

The scripts in `scripts/field_data/` reproduce the exploratory viewer and
Dedinje elevation plots. The supplied data is not included in this repository.
The `.3ga` format, geographic alignment, signal units and survey coordinate
datum have **not** been vendor-verified; overlays are for visualization, not
calibration or model training. The `.3ga` layers are labeled predicted signal,
not antenna gain.

Build a self-contained offline viewer (Python standard library only):
```bash
python scripts/field_data/build_grid_viewer.py /path/to/field-data /path/to/grid-viewer.html
```
Open the HTML in a modern browser supporting `DecompressionStream`. It embeds
the signal grids, so treat the output as sensitive wherever the input is sensitive.

For the Dedinje survey and overlay plots, install the optional dependencies:
```bash
pip install -r requirements-field-data.txt
```
Download the public [Copernicus GLO-30 N44 E020 tile](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N44_00_E020_00_DEM/Copernicus_DSM_COG_10_N44_00_E020_00_DEM.tif)
and supply its path:
```bash
python scripts/field_data/plot_dedinje.py /path/to/field-data /path/to/N44_E020.tif /path/to/measurements.png
python scripts/field_data/plot_dedinje.py /path/to/field-data /path/to/N44_E020.tif /path/to/overlay.png --overlay
```
These plots are specific to the BG22D1–D3 files and that tile. Copernicus is a
**surface** elevation model including vegetation and buildings, not bare-earth
terrain; see the [dataset and licence](https://registry.opendata.aws/copernicus-dem/).
The overlay assumes EPSG:3909, the Serbia-specific transformation, 40 m pixels,
and a particular grid origin and row orientation. Survey coordinates are
plotted as if WGS84. Those assumptions need independent confirmation.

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
    "name": "unet"
    
  },
  "training": {
    "batch_size": 16,
    "epochs": 150,
    "model_out": "./output/best_model.pth"
    ...
  },
  "output": {
    "metrics_out": "./output/metrics.txt"
  }
}
```

## Extending
- Add new models in `src/python/models/` and update `get_model` in `train.py`.
- Add new preprocessing or postprocessing steps as needed.


