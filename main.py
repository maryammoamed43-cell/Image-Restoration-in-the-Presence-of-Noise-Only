"""Run project parts 1-4: preprocessing, noise, Mean Filter, Median Filter.

Usage:
    python main.py
    python main.py data/noise.png
"""
from pathlib import Path
import sys
import cv2
import matplotlib.pyplot as plt

from preprocessing import choose_image, load_and_preprocess
from noise_addition import generate_noise_versions
from mean_filter import apply_all_mean_filters
from median_filter import apply_all_median_filters
from gaussian_filter import apply_all_gaussian_filters

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"


def save_preprocessing_views(original_rgb, gray):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    axes[1].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Grayscale Image")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT / "01_original_vs_grayscale.png", dpi=150)
    plt.close(fig)


def save_filter_comparison(noisy, filtered, filter_name, image_name, output_dir):
    kernels = (3, 5, 7)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    axes[0].imshow(noisy, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Noisy input")
    for ax, kernel in zip(axes[1:], kernels):
        ax.imshow(filtered[kernel], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{filter_name} {kernel}x{kernel}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{filter_name} Comparison - {image_name}")
    fig.tight_layout()
    fig.savefig(output_dir / f"{image_name}_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(image_path):
    OUTPUT.mkdir(exist_ok=True)
    noisy_dir = OUTPUT / "noisy_images"
    mean_dir = OUTPUT / "mean_filter_results"
    median_dir = OUTPUT / "median_filter_results"
    gaussian_dir = OUTPUT / "gaussian_filter_results"
    noisy_dir.mkdir(exist_ok=True)
    mean_dir.mkdir(exist_ok=True)
    median_dir.mkdir(exist_ok=True)
    gaussian_dir.mkdir(exist_ok=True)

    _, original_rgb, gray = load_and_preprocess(image_path)
    cv2.imwrite(str(OUTPUT / "grayscale.png"), gray)
    save_preprocessing_views(original_rgb, gray)

    noise_versions = generate_noise_versions(gray)
    for name, noisy in noise_versions.items():
        cv2.imwrite(str(noisy_dir / f"{name}.png"), noisy)

        # Person 3: Mean Filter
        mean_results = apply_all_mean_filters(noisy)
        for kernel, result in mean_results.items():
            cv2.imwrite(str(mean_dir / f"{name}_mean_{kernel}x{kernel}.png"), result)
        save_filter_comparison(noisy, mean_results, "Mean Filter", name, mean_dir)

        # Person 4: Median Filter
        median_results = apply_all_median_filters(noisy)
        for kernel, result in median_results.items():
            cv2.imwrite(str(median_dir / f"{name}_median_{kernel}x{kernel}.png"), result)
        save_filter_comparison(noisy, median_results, "Median Filter", name, median_dir)

        # Person 5: Gaussian Filter
        gaussian_results = apply_all_gaussian_filters(noisy)
        for kernel, result in gaussian_results.items():
            cv2.imwrite(
                str(gaussian_dir / f"{name}_gaussian_{kernel}x{kernel}.png"),
                result
            )
        save_filter_comparison(
            noisy, gaussian_results, "Gaussian Filter", name, gaussian_dir
        )

    print("Pipeline completed successfully.")
    print(f"Original image: {image_path}")
    print(f"Grayscale and preprocessing preview: {OUTPUT}")
    print(f"Noisy images: {noisy_dir}")
    print(f"Mean Filter results: {mean_dir}")
    print(f"Median Filter results: {median_dir}")
    print(f"Gaussian Filter results: {gaussian_dir}")
    print("Generated: 6 noisy images and 18 filtered images for each of Mean, Median, and Gaussian filters.")
    print("Each filter also has 6 comparison figures.")


if __name__ == "__main__":
    selected = sys.argv[1] if len(sys.argv) > 1 else choose_image()
    if not selected:
        print("No image selected. Exiting.")
        raise SystemExit(0)
    run_pipeline(selected)
