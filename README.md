# E. coli Multilayer Perceptron

This educational project implements a small multilayer perceptron (MLP) in
plain Python to demonstrate the calculations behind binary classification.
It uses the E. coli localization dataset and keeps only the `cp` and `im`
classes. The seven numeric features are z-score normalized, and the labels are
encoded as `cp = 0` and `im = 1`.

The implementation includes:

- Single-neuron, hidden-layer, and sigmoid output-layer forward passes
- Sigmoid and ReLU hidden-layer activation functions
- A training mode with binary cross-entropy, backpropagation, and stochastic
  gradient descent
- Scripts to generate activation-function and training-loss plots

The neural-network calculations use Python's standard library. Matplotlib is
used to create plots; no deep-learning framework is required.

## Requirements and prerequisites

- Python 3.14 (the version used to test the project)
- `pip`, included with Python
- The dataset at `Data/ecoli.csv` (included in this repository)
- Internet access when installing Matplotlib, unless it is already available

## Setup

Run these commands from the project root in Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` installs Matplotlib (`>=3.11,<4`). If Python 3.14 is not
available, use another Python version supported by the selected Matplotlib
release and substitute its launcher version in the first command.

## Run

Run the forward-pass demonstration with either hidden-layer activation:

```powershell
.\.venv\Scripts\python.exe .\Scripts\prepare_data.py
.\.venv\Scripts\python.exe .\Scripts\prepare_data.py --hidden-activation relu
```

The default mode is `forward-only` with sigmoid activation. To train the MLP
with the default settings (2,000 epochs, hidden size 8, learning rate 0.05):

```powershell
.\.venv\Scripts\python.exe .\Scripts\prepare_data.py --mode train
```

Training settings can be adjusted with `--epochs`, `--learning-rate`,
`--hidden-size`, `--print-every`, and `--seed`. For example:

```powershell
.\.venv\Scripts\python.exe .\Scripts\prepare_data.py --mode train --hidden-activation relu --epochs 500
```

Generate plots with:

```powershell
.\.venv\Scripts\python.exe .\Scripts\plot_activations.py
.\.venv\Scripts\python.exe .\Scripts\plot_loss.py
```

The plot scripts save `activation_functions.png` and `loss_curve.png` in
`Output/`. The assignment hand-in PDFs and their editable Markdown sources are
in `Documents/`. Keep the project folders in place because scripts locate the
data and output paths relative to their own files.

## Project layout

- `Data/ecoli.csv` — E. coli dataset
- `Scripts/prepare_data.py` — data preparation and MLP forward/training logic
- `Scripts/plot_activations.py` — activation-function plot generator
- `Scripts/plot_loss.py` — training-loss plot generator
- `Input/` — assignment material
- `Documents/DNN_Forward_Pass_Hand_In.pdf` — forward-pass hand-in with activation plots
- `Documents/DNN_Backprop_Hand_In.pdf` — backpropagation hand-in with training accuracy
- `Documents/` — hand-in PDFs, editable Markdown sources, and detailed forward-pass notes
- `Output/` — generated activation and loss plots
- `Documents/06 - Backprop Assignment Report.md` — detailed backprop assignment report
- `Plan/` — project plan
- `Journal/` — local project notes
