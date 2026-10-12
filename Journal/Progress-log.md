# Progress Log

## 2026-10-05 - Planning

- Reviewed the assignment scope for a from-scratch Python MLP. This assignment covers data preparation, a fixed-weight forward pass, sigmoid and ReLU activations, and activation plots. Backpropagation and training are reserved for the next assignment.
- Confirmed the task uses the E. coli `cp` and `im` classes and seven numeric features in columns 2-8. The statement that there are eight numeric features is treated as a typo, consistent with the available CSV.
- Agreed on a guided learning workflow: the assistant leads implementation in small explained steps, while the student stays involved through simple checks, choices, and manageable edits.
- Clarified the forward-pass teaching sequence: first one neuron, `z = w^T x + b` followed by `a = g(z)`; then a full layer, `Z = W X + b` followed by elementwise `A = g(Z)`.
- No implementation has started yet.

### Next session

Begin with data preparation. Confirm dependency constraints and assignment requirements, inspect the CSV and selected classes, then implement and explain the loading and filtering in a small increment.

## 2026-10-06 - Data Preparation

- Added `prepare_data.py` using only the Python standard library; it was later relocated to `Scripts/prepare_data.py`.
- Filtered the CSV to `cp` and `im`, encoded them as 0 and 1, and selected the seven named numeric features.
- Implemented z-score normalization. A zero standard deviation is handled by returning 0 for that normalized feature value.
- Ran the script with the project `.venv`: 220 rows were retained (`cp=143`, `im=77`), with seven features per row. `CHG` has a standard deviation of 0 in this filtered data.
- Report note: every selected `cp`/`im` row has `CHG=0.5`, so its mean is 0.5 and its standard deviation is 0. The z-score formula would be undefined (`0/0`); the implementation maps this constant column to 0. Because `CHG` has no variation in this two-class subset, it cannot distinguish `cp` from `im`. Include this explanation in the project report.
- The system `python` command was unavailable, but the existing project interpreter at `.venv\Scripts\python.exe` worked.

The next step from data preparation was completed in the Single Neuron entry below.

## 2026-10-06 - Single Neuron

- Added `sigmoid`, `relu`, and `single_neuron_forward` to `Scripts/prepare_data.py`.
- The neuron checks that the input and weight counts match, calculates the weighted sum plus bias, then applies the activation passed into the function.
- Verified the fixed example in `.venv`: `z=-0.75`, sigmoid output `0.3208`, and ReLU output `0.0000`.

### Next step

The next step from the single-neuron entry was completed in the hidden-layer entry below.

## 2026-10-06 - Report and File Organization

- Created `Output/Project-Report.md` to document the data preparation and fixed-weight single-neuron calculation, including the hand calculation and verified sigmoid/ReLU outputs.
- Moved `prepare_data.py` from `Output/` to `Scripts/` to separate source code from reports and results.
- Ran `Scripts/prepare_data.py` with the project `.venv` after the move; data loading and the fixed-neuron outputs remained unchanged.

## 2026-10-07 - Hidden Layer

- Added `dense_layer_forward` to `Scripts/prepare_data.py`. It applies the verified single-neuron calculation to each row of a weight matrix and returns the pre-activations and activations.
- Verified a two-neuron example with seven inputs per neuron: `Z=[-0.75, 0.35]`; sigmoid outputs `[0.3208, 0.5866]`; ReLU outputs `[0.0, 0.35]`.
- Added the hidden-layer dimensions and fixed-weight calculation to `Output/Project-Report.md`.

### Next step

The next step from the hidden-layer entry was completed in the output-layer entry below.

### Session End

Work paused for the evening after the single-neuron forward pass was verified and documented. Next session: implement and hand-check a full hidden layer with fixed weights.

## 2026-10-07 - Output Layer

- Added `output_layer_forward` to `Scripts/prepare_data.py`. It applies sigmoid to one output neuron's pre-activation and maps probabilities using a configurable threshold, defaulting to 0.5.
- Verified fixed-weight predictions: sigmoid hidden activation gives probability `0.5180` and class `im`; ReLU hidden activation gives probability `0.4775` and class `cp`.
- Documented the output-layer calculation and clarified that these hand-set weights demonstrate forward propagation rather than model accuracy in `Output/Project-Report.md`.

### Next step

Create and verify the sigmoid and ReLU activation plots.

## 2026-10-07 - Activation Plots

- Added Matplotlib to `requirements.txt` and installed it in the project `.venv`.
- Added `Scripts/plot_activations.py`, which plots sigmoid and ReLU side by side over `z` from -6 to 6, with labeled axes and separate y-scales.
- Generated and visually checked `Output/activation_functions.png`.
- Embedded the plot in `Output/Project-Report.md` and documented how to recreate it.

### Next step

Review the implementation and report against the assignment requirements. Training and backpropagation remain out of scope.

## 2026-10-07 - Full Assignment Text Reviewed

- Reviewed the complete assignment text shared by the student.
- Confirmed this assignment's listed tasks are data preparation, forward pass, sigmoid/ReLU, and activation plots. The final note explicitly defers backpropagation and training to the next assignment.
- Confirmed the assignment's "8 numerical features" statement conflicts with its columns 2-8 instruction and the CSV; continue using the seven numeric columns present in the data.

## 2026-10-07 - Runtime Activation Selection

- Added `--hidden-activation` to `Scripts/prepare_data.py`. The user can choose `sigmoid` or `relu` at runtime; sigmoid is the default.
- Verified both the default run and an explicit ReLU run. The selected function controls hidden-layer activations and the output-layer probability and class prediction.
- Confirmed `--help` lists both supported options and the default. Added example commands to `Output/Project-Report.md`.

### Next step

Review the implementation and report against the assignment requirements. Training and backpropagation remain out of scope.

## 2026-10-07 - Session Paused

- Paused work after completing the data preparation, fixed-weight forward-pass examples, runtime activation selection, and side-by-side activation plots.
- The report, plan, and journal reflect the completed scope. Next activity is a final requirements review; backpropagation and training remain for the next assignment.
