# E. coli MLP: Forward-Pass Detailed Notes

These notes retain the detailed calculations behind the forward-pass hand-in. The backpropagation assignment is documented separately in `DNN_Backprop_Hand_In.md`.

## Scope

This project builds a small multilayer perceptron from scratch in Python to understand its basic forward-pass calculations. The forward-pass assignment covers data preparation, a single neuron, a hidden layer, sigmoid and ReLU activations, and plots of the activation functions. Backpropagation and training are covered in the separate backpropagation hand-in.

The classification task uses only the `cp` and `im` labels and the seven numeric features `MCG`, `GVH`, `LIP`, `CHG`, `AAC`, `ALM1`, and `ALM2`. The statement that the dataset has eight numeric features is treated as a typo, consistent with columns 2-8 in the assignment and the provided CSV.

## Environment and Setup

The project was tested with Python 3.14.7 on Windows. The Python scripts use the standard library for CSV loading and MLP calculations. Matplotlib is the only direct external dependency, used to plot the activation functions; no deep-learning library is required. Its version requirement is recorded in `requirements.txt`.

From the project root in Windows PowerShell, create a virtual environment and install the dependency:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the forward-pass demonstration with either hidden activation, and generate the activation plot:

```powershell
.\.venv\Scripts\python.exe .\Scripts\prepare_data.py --hidden-activation sigmoid
.\.venv\Scripts\python.exe .\Scripts\prepare_data.py --hidden-activation relu
.\.venv\Scripts\python.exe .\Scripts\plot_activations.py
```

Keep the project layout intact: the dataset must be at `Data/ecoli.csv`, Python scripts in `Scripts/`, reports in `Documents/`, and generated plots in `Output/`. If Python 3.14 is unavailable, use a Python version supported by the Matplotlib requirement in `requirements.txt` to create the environment.

## Data Preparation

The script `Scripts/prepare_data.py` uses Python's standard library to load the CSV, retain the two selected classes, map `cp` to 0 and `im` to 1, and z-score normalize the features. Running it with the project `.venv` retained 220 rows: 143 `cp` and 77 `im`.

For the selected rows, every `CHG` value is 0.5. Therefore its standard deviation is 0, and the z-score formula would require the undefined division `0/0`. The implementation maps this constant feature to 0. With no variation in this subset, `CHG` cannot distinguish `cp` from `im`.

## Single-Neuron Calculation

A neuron first computes its weighted input plus bias:

$$
z = w^T x + b
$$

It then applies an activation function:

$$
a = g(z)
$$

The fixed values below are a hand-checkable demonstration, not learned parameters or a real dataset prediction.

| Quantity | Values |
| --- | --- |
| Input, $x$ | `[1, -1, 0.5, 0, -0.5, 1.5, -1]` |
| Weights, $w$ | `[0.2, 0.1, -0.4, 0.3, 0.2, -0.1, 0.5]` |
| Bias, $b$ | `0.1` |

The individual products are `[0.2, -0.1, -0.2, 0, -0.1, -0.15, -0.5]`, whose sum is `-0.85`. Adding the bias gives:

$$
z = -0.85 + 0.1 = -0.75
$$

The same `z` is passed to each activation to compare their behavior:

- Sigmoid: $g(z)=1/(1+e^{-z})$, giving approximately `0.3208`.
- ReLU: $g(z)=\max(0,z)$, giving `0`.

The implementation in `Scripts/prepare_data.py` prints `z=-0.7500`, sigmoid output `0.3208`, and ReLU output `0.0000`, matching the hand calculation. This verifies the arithmetic and activation selection for the single-neuron forward pass; it does not measure classification accuracy.

## Hidden-Layer Calculation

The same neuron calculation was extended to two neurons. Each row of the weight matrix contains one neuron's weights. For one input example, the dimensions are:

- Input vector: 7 features
- Weight matrix: 2 neurons by 7 features
- Bias vector: 2 values
- Pre-activation vector $Z$: 2 values
- Activation vector $A$: 2 values

The first hidden neuron reuses the single-neuron example, giving $z_1=-0.75$. For the second neuron, the weighted products sum to `0.40`; adding its bias of `-0.05` gives $z_2=0.35$. Together:

$$
Z = [-0.75, 0.35]
$$

Applying each activation elementwise gives:

- Sigmoid: $A \approx [0.3208, 0.5866]$.
- ReLU: $A = [0, 0.35]$.

The script produced these same values. This confirms that the layer applies the single-neuron calculation once per weight row and returns one activation per neuron. These are still fixed demonstration weights, not trained model parameters.

## Output-Layer Calculation

The output layer takes the two hidden activations and uses one neuron with two weights and one bias. Its output activation is sigmoid, so the result can be treated as a probability for class `im`. With a threshold of 0.5, probabilities at least 0.5 map to `im` (1); lower probabilities map to `cp` (0).

For this fixed example, the output weights are `[0.8, -0.4]` and the bias is `0.05`:

| Hidden activation | Output pre-activation $z$ | Sigmoid probability | Predicted class |
| --- | ---: | ---: | --- |
| Sigmoid: `[0.3208, 0.5866]` | `0.0720` | `0.5180` | `im` |
| ReLU: `[0, 0.35]` | `-0.0900` | `0.4775` | `cp` |

These predictions demonstrate how the selected hidden activation affects the later forward-pass values. The weights are hand-chosen, so these are not learned predictions and do not measure classification accuracy.

## Choosing the Hidden Activation

Sigmoid and ReLU transform the same pre-activation value in different ways. Sigmoid maps any input to a value between 0 and 1, changing smoothly but becoming nearly flat for very large positive or negative inputs. ReLU returns 0 for negative inputs and keeps positive inputs unchanged. Thus, sigmoid compresses both positive and negative values, while ReLU preserves the scale of positive values and removes negative ones.

There is no single best hidden-layer activation for every task. This assignment makes the choice explicit so the forward-pass behavior can be compared. With the fixed example, sigmoid and ReLU produce different hidden values and therefore different output probabilities; because these weights are not trained, that difference does not indicate which activation classifies better. The output neuron uses sigmoid in both cases because its value is interpreted as a probability for the binary `im` class, with a 0.5 threshold for choosing `im` or `cp`.

The hidden-layer activation can be selected when running the script. Sigmoid is the default; use `--hidden-activation` to choose either supported function:

```powershell
.\.venv\Scripts\python.exe .\Scripts\prepare_data.py --hidden-activation sigmoid
.\.venv\Scripts\python.exe .\Scripts\prepare_data.py --hidden-activation relu
```

The selected function is applied to each hidden-layer neuron. The output neuron continues to use sigmoid to produce the binary probability.

## Activation-Function Plots

The following plots show each activation as a function of its input $z$, evaluated from -6 to 6. They are independent of the example observations and weights used in the forward-pass demonstration. Separate panels keep each function's output scale readable.

![Sigmoid and ReLU activation functions shown side by side](../Output/activation_functions.png)

The plot is generated by `Scripts/plot_activations.py` using Matplotlib. Run it with the project environment to recreate `Output/activation_functions.png`:

```powershell
.\.venv\Scripts\python.exe .\Scripts\plot_activations.py
```

## Verification checklist completed

The implementation was verified with the following checks before accepting the forward-pass result:

- The input vector length was checked against the weight vector length in `single_neuron_forward`; a mismatch raises a clear error.
- Each hidden neuron was verified to have exactly one bias, and the hidden layer was evaluated neuron-by-neuron in `dense_layer_forward`.
- The hidden-layer outputs were then passed to the output neuron, confirming that the output layer uses the correct upstream activations.
- The same pre-activation value was evaluated with sigmoid and ReLU to confirm the two activation functions behave as expected.
- The output probability was checked to remain in the range `[0, 1]`, and the threshold rule `0.5` was applied to map it to `cp` or `im`.
- A fixed hand-check example was computed and compared to the script output, confirming the forward pass matches the expected values: `z=-0.7500`, sigmoid output `0.3208`, ReLU output `0.0000`, and output probability `0.5180` for the sigmoid hidden layer example.

These checks were carried out as part of the project validation and confirm that the hand-coded MLP forward pass behaves correctly for the tested examples.
