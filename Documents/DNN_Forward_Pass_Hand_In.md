# DNN Forward Pass — Hand-In

## Aim

This assignment implements the forward pass of a small multilayer perceptron (MLP) from scratch in Python. The aim is to make each step—from a feature vector to a binary prediction—clear and verifiable, rather than to present a trained classifier.

## Data preparation

The E. coli dataset is filtered to the `cp` and `im` classes. The implementation uses the seven numeric features `MCG`, `GVH`, `LIP`, `CHG`, `AAC`, `ALM1`, and `ALM2`, maps `cp` to 0 and `im` to 1, and applies z-score normalization. The selected data contains 220 records: 143 `cp` and 77 `im`. Because `CHG` is constant at 0.5 for these records, its standard deviation is zero; the implementation assigns normalized values of zero for that feature to avoid division by zero.

## Forward-pass implementation

A neuron calculates the dot product of its inputs and weights, adds a bias, and applies an activation function. The implementation builds on this calculation to evaluate a dense hidden layer and a single sigmoid output neuron. The hidden activation can be selected as sigmoid or ReLU, while the output probability is converted to a class using a threshold of 0.5.

For a fixed, hand-checkable example, the weighted sum is `-0.85`; adding the bias `0.1` gives `z = -0.75`. Sigmoid then returns approximately `0.3208`, while ReLU returns `0`. In a two-neuron example the hidden pre-activations are `[-0.75, 0.35]`, which become `[0.3208, 0.5866]` with sigmoid and `[0, 0.35]` with ReLU. Using the fixed output weights and bias, these hidden outputs produce probabilities of `0.5180` and `0.4775`, respectively.

These are deliberately chosen demonstration weights, not values learned from the dataset. The examples verify the calculation and show how the activation choice affects the output; they do not measure classification accuracy or establish that either activation is better.

## Activation functions

The plots compare sigmoid, which smoothly maps inputs to values between 0 and 1, with ReLU, which clips negative inputs to zero and leaves positive inputs unchanged.

![Sigmoid and ReLU activation functions](../Output/activation_functions.png)

## Verification

The script was run on the selected dataset and its fixed examples were checked against hand calculations. The single-neuron result was `z = -0.7500`, with sigmoid output `0.3208` and ReLU output `0.0000`; the hidden-layer and output-layer values also matched the expected results above. Input/weight dimensions, hidden-layer biases, output probability range, and the 0.5 class threshold are checked in the implementation.

## Conclusion

This assignment helped me understand how a neural network turns input features into an output one calculation at a time. The hand-checked examples confirmed that the neuron, hidden-layer, and output-layer calculations work as expected. Comparing sigmoid and ReLU showed how the hidden activation changes the values passed to the output neuron. Since the example weights were fixed by hand, the resulting predictions should not be mistaken for model accuracy. The completed forward pass provides a clear foundation for the backpropagation and training assignment.

## Tools

The project was tested with Python 3.14.7 on Windows. The MLP calculations use Python's standard library; Matplotlib generates the activation plots. Coding agent used: GitHub Copilot (Copilot SDK in VS Code).

Source code: https://github.com/taddei68/multilayer-perceptron.git
