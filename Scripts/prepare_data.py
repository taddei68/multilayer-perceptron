import argparse
import csv
import math
import random
from collections import Counter
from pathlib import Path


DATA_PATH = Path(__file__).resolve().parents[1] / "Data" / "ecoli.csv"
FEATURE_COLUMNS = ("MCG", "GVH", "LIP", "CHG", "AAC", "ALM1", "ALM2")
LABEL_MAP = {"cp": 0, "im": 1}
LABEL_NAMES = {0: "cp", 1: "im"}


def load_binary_dataset(path=DATA_PATH):
    """Load cp/im rows and return raw features, encoded labels, and counts."""
    features = []
    labels = []

    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            label = row["SITE"].strip()
            if label not in LABEL_MAP:
                continue

            feature_row = [float(row[column]) for column in FEATURE_COLUMNS]
            features.append(feature_row)
            labels.append(LABEL_MAP[label])

    if not features:
        raise ValueError("No rows for classes 'cp' or 'im' were found.")

    return features, labels, Counter(labels)


def z_score_normalize(features):
    """Normalize each feature column using its mean and population std dev."""
    column_count = len(features[0])
    means = []
    standard_deviations = []

    for column_index in range(column_count):
        values = [row[column_index] for row in features]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        standard_deviation = math.sqrt(variance)

        means.append(mean)
        standard_deviations.append(standard_deviation)

    normalized = []
    for row in features:
        normalized_row = []
        for column_index, value in enumerate(row):
            standard_deviation = standard_deviations[column_index]
            if standard_deviation == 0:
                normalized_row.append(0.0)
            else:
                normalized_row.append(
                    (value - means[column_index]) / standard_deviation
                )
        normalized.append(normalized_row)

    return normalized, means, standard_deviations


def sigmoid(value):
    if value >= 0:
        exponent = math.exp(-value)
        return 1 / (1 + exponent)
    exponent = math.exp(value)
    return exponent / (1 + exponent)


def relu(value):
    return max(0.0, value)


def sigmoid_derivative(value):
    activated = sigmoid(value)
    return activated * (1 - activated)


def relu_derivative(value):
    return 1.0 if value > 0 else 0.0


def binary_cross_entropy(probability, label):
    clipped_probability = min(max(probability, 1e-12), 1 - 1e-12)
    return -(label * math.log(clipped_probability) + (1 - label) * math.log(1 - clipped_probability))


def single_neuron_forward(inputs, weights, bias, activation):
    if len(inputs) != len(weights):
        raise ValueError("The number of inputs must match the number of weights.")

    weighted_sum = sum(input_value * weight for input_value, weight in zip(inputs, weights))
    z = weighted_sum + bias
    activation_value = activation(z)
    return z, activation_value


def dense_layer_forward(inputs, weights, biases, activation):
    if len(weights) != len(biases):
        raise ValueError("Each neuron must have exactly one bias.")

    pre_activations = []
    activations = []

    for neuron_weights, bias in zip(weights, biases):
        z, activation_value = single_neuron_forward(
            inputs, neuron_weights, bias, activation
        )
        pre_activations.append(z)
        activations.append(activation_value)

    return pre_activations, activations


def output_layer_forward(inputs, weights, bias, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("The prediction threshold must be between 0 and 1.")

    z, probability = single_neuron_forward(inputs, weights, bias, sigmoid)
    predicted_label = 1 if probability >= threshold else 0
    return z, probability, predicted_label


def initialize_parameters(feature_count, hidden_size, hidden_activation, seed=42):
    rng = random.Random(seed)
    hidden_weights = []
    for _ in range(hidden_size):
        hidden_weights.append([
            rng.uniform(-0.5, 0.5) / max(1.0, math.sqrt(feature_count))
            for _ in range(feature_count)
        ])
    hidden_biases = [rng.uniform(-0.1, 0.1) for _ in range(hidden_size)]
    output_weights = [
        rng.uniform(-0.5, 0.5) / max(1.0, math.sqrt(hidden_size))
        for _ in range(hidden_size)
    ]
    output_bias = rng.uniform(-0.1, 0.1)
    return hidden_weights, hidden_biases, output_weights, output_bias


def evaluate_predictions(features, labels, hidden_weights, hidden_biases, output_weights, output_bias, hidden_activation, threshold=0.5):
    correct_predictions = 0
    sample_predictions = []

    for index, (row, true_label) in enumerate(zip(features, labels)):
        _, hidden_activations = dense_layer_forward(
            row, hidden_weights, hidden_biases, hidden_activation
        )
        _, probability, predicted_label = output_layer_forward(
            hidden_activations, output_weights, output_bias, threshold=threshold
        )
        if predicted_label == true_label:
            correct_predictions += 1

        if len(sample_predictions) < 5:
            sample_predictions.append(
                (index, true_label, predicted_label, probability)
            )

    accuracy = correct_predictions / len(features)
    return accuracy, sample_predictions


def train_network(
    features,
    labels,
    hidden_size=8,
    hidden_activation="sigmoid",
    learning_rate=0.05,
    epochs=2000,
    print_every=100,
    seed=42,
):
    activation_functions = {"sigmoid": sigmoid, "relu": relu}
    activation = activation_functions[hidden_activation]
    hidden_weights, hidden_biases, output_weights, output_bias = initialize_parameters(
        len(features[0]), hidden_size, hidden_activation, seed=seed
    )

    losses = []
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for sample, true_label in zip(features, labels):
            hidden_pre_activations, hidden_activations = dense_layer_forward(
                sample, hidden_weights, hidden_biases, activation
            )
            _, probability, _ = output_layer_forward(
                hidden_activations, output_weights, output_bias
            )

            sample_loss = binary_cross_entropy(probability, true_label)
            epoch_loss += sample_loss

            # Binary cross-entropy with a sigmoid output neuron gives:
            # dL/dz_out = probability - true_label.
            # This is the gradient that drives the output-layer update.
            output_error = probability - true_label

            hidden_errors = []
            for neuron_index, hidden_pre_activation in enumerate(hidden_pre_activations):
                if hidden_activation == "sigmoid":
                    derivative = sigmoid_derivative(hidden_pre_activation)
                else:
                    derivative = relu_derivative(hidden_pre_activation)

                # Chain rule for the hidden layer:
                # dL/dz_hidden = (dL/dz_out * output_weight) * activation'(z_hidden)
                hidden_errors.append(output_error * output_weights[neuron_index] * derivative)

            # Stochastic gradient descent updates for hidden layer parameters.
            for neuron_index in range(hidden_size):
                for feature_index, feature_value in enumerate(sample):
                    hidden_weights[neuron_index][feature_index] -= (
                        learning_rate * hidden_errors[neuron_index] * feature_value
                    )
                hidden_biases[neuron_index] -= learning_rate * hidden_errors[neuron_index]

            # Output-layer updates: w_out -= lr * (p - y) * a_hidden
            # and b_out -= lr * (p - y).
            for neuron_index in range(hidden_size):
                output_weights[neuron_index] -= (
                    learning_rate * output_error * hidden_activations[neuron_index]
                )
            output_bias -= learning_rate * output_error

        mean_loss = epoch_loss / len(features)
        losses.append(mean_loss)

        if epoch % print_every == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}: loss={mean_loss:.6f}")

    final_accuracy, sample_predictions = evaluate_predictions(
        features,
        labels,
        hidden_weights,
        hidden_biases,
        output_weights,
        output_bias,
        activation,
    )

    return {
        "hidden_weights": hidden_weights,
        "hidden_biases": hidden_biases,
        "output_weights": output_weights,
        "output_bias": output_bias,
        "losses": losses,
        "accuracy": final_accuracy,
        "sample_predictions": sample_predictions,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the E. coli MLP in forward-only or learning-enabled mode."
    )
    parser.add_argument(
        "--mode",
        choices=("forward-only", "train"),
        default="forward-only",
        help="execution mode: forward-only keeps the original demo; train runs SGD and evaluation",
    )
    parser.add_argument(
        "--hidden-activation",
        choices=("sigmoid", "relu"),
        default="sigmoid",
        help="activation function to use in the hidden layer (default: sigmoid)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2000,
        help="number of SGD epochs used in training mode (default: 2000)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.05,
        help="learning rate for SGD in training mode (default: 0.05)",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=8,
        help="number of hidden neurons in training mode (default: 8)",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=100,
        help="print training loss every N epochs in training mode",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="random seed used for parameter initialization in training mode",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    features, labels, label_counts = load_binary_dataset()
    normalized_features, means, standard_deviations = z_score_normalize(features)
    activation_functions = {"sigmoid": sigmoid, "relu": relu}
    hidden_activation = activation_functions[args.hidden_activation]

    print(f"Rows kept (cp/im): {len(features)}")
    print(f"Label counts: cp={label_counts[0]}, im={label_counts[1]}")
    print(f"Features per row: {len(FEATURE_COLUMNS)}")
    print(f"First raw row: {features[0]}")
    print(f"First normalized row: {normalized_features[0]}")
    print(f"Encoded first label: {labels[0]}")

    if args.mode == "forward-only":
        example_inputs = [1.0, -1.0, 0.5, 0.0, -0.5, 1.5, -1.0]
        example_weights = [0.2, 0.1, -0.4, 0.3, 0.2, -0.1, 0.5]
        example_bias = 0.1
        z, sigmoid_output = single_neuron_forward(
            example_inputs, example_weights, example_bias, sigmoid
        )
        _, relu_output = single_neuron_forward(
            example_inputs, example_weights, example_bias, relu
        )
        hidden_weights = [
            example_weights,
            [-0.1, 0.2, 0.1, 0.0, -0.3, 0.2, -0.2],
        ]
        hidden_biases = [example_bias, -0.05]
        hidden_z, hidden_outputs = dense_layer_forward(
            example_inputs, hidden_weights, hidden_biases, hidden_activation
        )
        output_weights = [0.8, -0.4]
        output_bias = 0.05
        output_z, probability, prediction = output_layer_forward(
            hidden_outputs, output_weights, output_bias
        )

        print(f"Single-neuron z: {z:.4f}")
        print(f"Single-neuron sigmoid output: {sigmoid_output:.4f}")
        print(f"Single-neuron ReLU output: {relu_output:.4f}")
        print(f"Selected hidden activation: {args.hidden_activation}")
        print(f"Hidden-layer z values: {[round(value, 4) for value in hidden_z]}")
        print(f"Hidden-layer outputs: {[round(value, 4) for value in hidden_outputs]}")
        print(
            "Output layer: "
            f"z={output_z:.4f}, probability={probability:.4f}, "
            f"prediction={LABEL_NAMES[prediction]}"
        )
        print(f"Feature means: {[round(value, 4) for value in means]}")
        print(
            "Feature standard deviations: "
            f"{[round(value, 4) for value in standard_deviations]}"
        )
        return

    training_result = train_network(
        normalized_features,
        labels,
        hidden_size=args.hidden_size,
        hidden_activation=args.hidden_activation,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        print_every=args.print_every,
        seed=args.seed,
    )

    print(f"Training hidden activation: {args.hidden_activation}")
    print(f"Training epochs: {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Final training accuracy: {training_result['accuracy']:.4f}")
    for sample_index, true_label, predicted_label, probability in training_result["sample_predictions"]:
        print(
            f"Example {sample_index}: true={LABEL_NAMES[true_label]}, "
            f"predicted={LABEL_NAMES[predicted_label]}, probability={probability:.4f}"
        )


if __name__ == "__main__":
    main()