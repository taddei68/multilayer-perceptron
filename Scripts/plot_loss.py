from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from prepare_data import load_binary_dataset, train_network, z_score_normalize


def main():
    features, labels, _ = load_binary_dataset()
    normalized_features, _, _ = z_score_normalize(features)

    training_result = train_network(
        normalized_features,
        labels,
        hidden_size=8,
        hidden_activation="sigmoid",
        learning_rate=0.05,
        epochs=200,
        print_every=50,
        seed=42,
    )

    epochs = list(range(1, len(training_result["losses"]) + 1))
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(epochs, training_result["losses"], color="royalblue", linewidth=2)
    axis.set_title("Training loss over epochs")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Binary cross-entropy loss")
    axis.grid(True, alpha=0.3)

    figure.tight_layout()
    output_path = Path(__file__).resolve().parents[1] / "Output" / "loss_curve.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    print(f"Saved loss curve to {output_path}")


if __name__ == "__main__":
    main()
