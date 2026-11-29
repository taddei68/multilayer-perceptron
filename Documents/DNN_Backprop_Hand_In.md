# DNN Backpropagation — Hand-In

## Aim

This assignment extends the forward-pass MLP with a learning process. It implements binary cross-entropy loss, backpropagation through the hidden and output layers, stochastic gradient descent (SGD), and an evaluation of the resulting classifier.

## Method

The program uses the same E. coli subset and feature preparation as the forward-pass assignment: 220 records from classes `cp` and `im`, seven z-score-normalized numeric features, and integer labels (`cp = 0`, `im = 1`). A sigmoid output neuron returns a probability for `im`. Binary cross-entropy measures the difference between that probability and the true label; probabilities are clipped slightly during loss calculation to avoid taking the logarithm of zero.

For the sigmoid output with binary cross-entropy, the output error signal is `p - y`. The code propagates this signal back through each hidden unit using the selected activation derivative, then updates weights and biases with SGD. The hidden activation is sigmoid for the reported run.

## Training configuration and results

The reported run used 8 hidden neurons, a learning rate of `0.05`, 200 epochs, and random seed `42`. Mean training loss decreased over the run:

- Epoch 1: `0.361208`
- Epoch 50: `0.049191`
- Epoch 100: `0.037468`
- Epoch 150: `0.031764`
- Epoch 200: `0.028534`

![Training loss over 200 epochs](../Output/loss_curve.png)

After training, the model correctly classified 217 of the 220 records, for a training accuracy of **98.64%**. The first five examples shown by the program were all `cp` records and were classified as `cp`. This accuracy is measured on the same dataset used for training, as requested by the assignment; it is not an independent test-set result, so it should not be read as a measure of performance on unseen data.

## Conclusion

In this assignment I extended the forward pass so the network can learn from its errors. Binary cross-entropy gave a clear measure of prediction error, and backpropagation supplied gradients for updating both layers. Over 200 epochs the mean loss fell from `0.361208` to `0.028534`, showing steady improvement on the training data. The final training accuracy was 98.64%, or 217 correct predictions out of 220. Because accuracy was measured on the same records used for training, a separate test set would be needed to judge how well the model generalizes.

## Tools

The project was tested with Python 3.14.7 on Windows. The neural-network calculations use Python's standard library; Matplotlib generates the loss plot. Coding agent used: GitHub Copilot (Copilot SDK in VS Code).

Source code: https://github.com/taddei68/multilayer-perceptron.git
