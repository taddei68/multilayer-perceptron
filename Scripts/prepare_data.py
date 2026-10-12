import argparse
import csv
import math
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
    return 1 / (1 + math.exp(-value))


def relu(value):
    return max(0.0, value)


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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a fixed-weight E. coli MLP forward-pass demonstration."
    )
    parser.add_argument(
        "--hidden-activation",
        choices=("sigmoid", "relu"),
        default="sigmoid",
        help="activation function to use in the hidden layer (default: sigmoid)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    features, labels, label_counts = load_binary_dataset()
    normalized_features, means, standard_deviations = z_score_normalize(features)
    activation_functions = {"sigmoid": sigmoid, "relu": relu}
    hidden_activation = activation_functions[args.hidden_activation]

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

    print(f"Rows kept (cp/im): {len(features)}")
    print(f"Label counts: cp={label_counts[0]}, im={label_counts[1]}")
    print(f"Features per row: {len(FEATURE_COLUMNS)}")
    print(f"First raw row: {features[0]}")
    print(f"First normalized row: {normalized_features[0]}")
    print(f"Encoded first label: {labels[0]}")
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


if __name__ == "__main__":
    main()