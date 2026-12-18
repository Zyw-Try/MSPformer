# MSPformer

Official source code for **MSPformer: A Lightweight Spatio-Temporal Transformer with Multivariable Meteorological Inputs for Precipitation Nowcasting**.

This repository provides the MSPformer architecture together with the main training and evaluation code used for the ERA5 EU-50 experiment.

## Repository structure

```text
MSPformer/
├── mspformer.py
├── train.py
├── evaluate.py
├── common/
│   ├── metrics.py
├── requirements-train.txt
└── requirements-data.txt
```

## Environment

The reference training environment used:

```text
Python 3.8
PyTorch 2.0.0
CUDA 11.8
```

Install the training and evaluation dependencies with:

```bash
pip install -r requirements-train.txt
```

`requirements-data.txt` contains optional dependencies used for data preparation.

## Model configuration

The default MSPformer configuration used in the paper is:

```text
Input length:        6 h
Forecast horizon:    1 h
Input variables:     precipitation, 100-m wind speed, 2-m temperature
Input size:          6 x 3 x 96 x 96
Patch scales:        4, 8, 16
Embedding dimension: 128
Attention heads:     8
SDAB depth:          4
Output size:         1 x 1 x 96 x 96
Trainable parameters: 3.95 M
FLOPs:               5.89 G
```

## Data

The data used in this study are obtained from the WF-UNet repository:

https://github.com/christoskaparakis/WF-UNet

According to the repository instructions, the raw data are available upon reasonable request from the original data provider at:

```text
s.mehrkanoon@uu.nl
```

The data subset creation code is available from the WF-UNet repository.

For the EU-50 experiment, each sample contains six hourly input fields and one one-hour-ahead precipitation target. MSPformer uses the upper-left `96 x 96` spatial crop.

The expected HDF5 training group contains:

```text
/train/tp_images
/train/u100_images
/train/v100_images
/train/t2m_images
```

The training loader reads the first six input hours and the following precipitation field as the target.

## Normalization

The ERA5 EU-50 training and evaluation code uses the fixed statistics from the Western Europe training data:

```text
TP_MAX   = 0.024250908
WIND_MAX = 57.93521987
T2M_MEAN = 284.7477378
T2M_STD  = 6.28920257
EPS      = 1e-6
```

The three input channels are normalized as:

```text
tp    = tp / (TP_MAX + EPS)
ws100 = ws100 / (WIND_MAX + EPS)
t2m   = (t2m - T2M_MEAN) / (T2M_STD + EPS)
```

where `ws100` is calculated from the 100-m zonal and meridional wind components.

## Training protocol

The `train` group is divided into 90% training samples and 10% validation samples using `split_seed=123`.

The main training settings are:

```text
Training seed:                  42
Train/validation split seed:   123
Batch size:                     6
Maximum epochs:                 200
Optimizer:                      Adam
Initial learning rate:          1e-3
Loss:                           MSE
Scheduler:                      ReduceLROnPlateau
Scheduler factor:               0.5
Scheduler patience:             10
Minimum learning rate:          1e-4
Early-stopping patience:        15
```

Run training with:

```bash
python train.py \
  --h5_path /path/to/eu50.h5 \
  --save_root ./checkpoints/eu50 \
  --batch_size 6 \
  --epochs 200 \
  --lr 0.001 \
  --seed 42 \
  --split_seed 123 \
  --device cuda
```

## Evaluation

`evaluate.py` evaluates prediction and reference arrays in the physical precipitation domain.

The default precipitation thresholds are:

```text
0.2, 0.5, 2, 5 mm/h
```

Run evaluation with:

```bash
python evaluate.py \
  --pred /path/to/predictions.npy \
  --truth /path/to/references.npy \
  --out_dir ./outputs/evaluation
```

The evaluation reports global error metrics and threshold-based precipitation scores, including Recall, F1, CSI, FAR, and HSS.

## Citation

If this code is useful for your research, please cite the corresponding MSPformer paper.
