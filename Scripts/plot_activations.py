from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from prepare_data import relu, sigmoid


def main():
    z_values = [step / 10 for step in range(-60, 61)]
    sigmoid_values = [sigmoid(value) for value in z_values]
    relu_values = [relu(value) for value in z_values]

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(z_values, sigmoid_values, color="royalblue")
    axes[0].set_title("Sigmoid")
    axes[0].set_xlabel("z")
    axes[0].set_ylabel("g(z)")
    axes[0].set_xlim(-6, 6)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(z_values, relu_values, color="darkorange")
    axes[1].set_title("ReLU")
    axes[1].set_xlabel("z")
    axes[1].set_ylabel("g(z)")
    axes[1].set_xlim(-6, 6)
    axes[1].set_ylim(-0.25, 6.5)
    axes[1].grid(True, alpha=0.3)

    figure.tight_layout()
    output_path = (
        Path(__file__).resolve().parents[1]
        / "Output"
        / "activation_functions.png"
    )
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    print(f"Saved activation plots to {output_path}")


if __name__ == "__main__":
    main()