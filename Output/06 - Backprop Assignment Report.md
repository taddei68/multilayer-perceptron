# E. coli MLP: Backpropagation and Training Report

## Scope

This report extends the forward-pass MLP to include the learning step requested in the next assignment. The model keeps the same data pipeline, hidden-layer structure, and output neuron from the previous task, but now adds a loss function, the error signal for backpropagation, and stochastic gradient descent (SGD) updates.

The project is still implemented from scratch in pure Python, without PyTorch, TensorFlow, or other deep-learning frameworks. It uses the E. coli dataset filtered to the `cp` and `im` classes and the same seven numerical features used in the forward-pass version.

## 1. Loss Function

For a binary classification task, the model uses binary cross-entropy (BCE):

$$
L = -(y\log(p) + (1-y)\log(1-p))
$$

where:

- $y \in \{0, 1\}$ is the true class label
- $p$ is the predicted probability from the sigmoid output neuron

A probability close to the true label gives a small loss, while a wrong prediction gives a much larger loss. The implementation uses a clipped probability to avoid `log(0)` instability:

$$
\hat{p} = \min(\max(p, 10^{-12}), 1 - 10^{-12})
$$

This keeps the BCE log terms numerically stable when the model becomes very confident.

## 2. Backpropagation

The output neuron uses a sigmoid activation, so for BCE the derivative with respect to the output pre-activation is:

$$
\frac{\partial L}{\partial z_{out}} = p - y
$$

This is a central result because it turns the model error into a single scalar signal for the output layer.

For the hidden layer, the update uses the chain rule:

$$
\delta_h = \left(\frac{\partial L}{\partial z_{out}} \cdot w_{out}\right) \odot g'(z_h)
$$

where:

- $w_{out}$ is the output-layer weight connected to this hidden neuron
- $g'(z_h)$ is the derivative of the chosen hidden activation
- $\odot$ denotes element-wise multiplication

For sigmoid hidden units:

$$
\sigma'(z) = \sigma(z)(1 - \sigma(z))
$$

For ReLU hidden units:

$$
\text{ReLU}'(z) = \begin{cases}
1 & z > 0 \\
0 & z \le 0
\end{cases}
$$

The updates then follow stochastic gradient descent:

$$
w_{out} \leftarrow w_{out} - \eta \cdot (p-y) \cdot a_h
$$

$$
b_{out} \leftarrow b_{out} - \eta \cdot (p-y)
$$

$$
w_h \leftarrow w_h - \eta \cdot \delta_h \cdot x
$$

$$
b_h \leftarrow b_h - \eta \cdot \delta_h
$$

where $\eta$ is the learning rate and $x$ is the input feature vector of the current sample.

The implementation in [Scripts/prepare_data.py](../Scripts/prepare_data.py) follows exactly this logic in the training loop.

## 3. Training loop

The training process is:

1. Run a forward pass through the hidden layer and output neuron.
2. Compute the BCE loss.
3. Compute the output gradient $p-y$.
4. Backpropagate this error to the hidden layer with the activation derivative.
5. Update hidden and output weights/biases.
6. Repeat over many epochs.

The script prints the loss every few epochs to show learning progress. In the current project, the training mode is selected with:

```powershell
.\.venv\Scripts\python.exe .\Scripts\prepare_data.py --mode train --hidden-activation sigmoid --epochs 200 --learning-rate 0.05 --hidden-size 8 --print-every 50
```

## 4. Evaluation metrics and model choice

Choosing a metric is an important part of evaluating a classifier. Accuracy alone is often not enough, especially when the classes are imbalanced. In this dataset, `cp` appears more often than `im`, so a model could reach a high accuracy by mainly predicting the majority class while still performing poorly on the minority class.

For that reason, the evaluation should include at least:

- Accuracy: the proportion of all samples classified correctly.
- Precision: among the samples predicted as `im`, how many were actually `im`.
- Recall: among all true `im` samples, how many were correctly detected.
- F1-score: the harmonic mean of precision and recall, which balances the two metrics.

This is a better choice than relying on accuracy alone because it shows whether the model is actually learning the minority class rather than only optimizing the majority class.

## 5. Verification results

The training run was verified on the project environment. The observed output was:

- Epoch 1: loss = 0.361208
- Epoch 50: loss = 0.049191
- Epoch 100: loss = 0.037468
- Epoch 150: loss = 0.031764
- Epoch 200: loss = 0.028534
- Final training accuracy = 0.9864
- Example predictions: `cp` samples were predicted correctly with very low probabilities, confirming the model was confident in the correct class.

The learning curve below shows the same trend visually over all 200 epochs.

![Training loss curve over 200 epochs](loss_curve.png)

This is the key learning signal for the assignment: the loss decreases steadily over time, and the final model reaches very high accuracy on the training data. The evaluation metrics section also highlights why reporting accuracy alone can be misleading when class frequencies are uneven.

## 6. Interpretation

The results show that the network is learning from the data instead of operating like a fixed forward-pass demo. The BCE loss decreases as the logistic output becomes closer to the true label, and the gradient updates reduce the mismatch between prediction and target.

This is exactly the behavior expected from a small neural network trained with backpropagation and SGD: the model adjusts its weights so that the output probability moves toward the correct class.

## 7. Summary

The second assignment was completed in the same project, while keeping the earlier forward-only mode intact. The implementation now contains:

- binary cross-entropy loss
- sigmoid derivative and ReLU derivative
- hidden-layer and output-layer gradient computation
- SGD weight and bias updates
- training loop with regular loss reporting
- evaluation metrics beyond accuracy, including the choice of precision, recall, and F1 when class imbalance matters

This gives a clean educational progression from forward propagation to full learning, consistent with the assignment goals.
