"""Performance evaluation for Person 7.

Compares Mean, Median and Gaussian restoration filters using the original
image as the reference and the filtered noisy image as the test image.
"""

from pathlib import Path
import csv

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def calculate_mse(reference, result):
    reference = reference.astype(np.float64)
    result = result.astype(np.float64)
    return float(np.mean((reference - result) ** 2))


def calculate_psnr(reference, result):
    mse = calculate_mse(reference, result)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10((255.0 ** 2) / mse))


def calculate_ssim(reference, result):
    return float(
        structural_similarity(
            reference,
            result,
            channel_axis=2 if reference.ndim == 3 else None,
            data_range=255
        )
    )


def evaluate_filters(original, noisy, kernel_size=3):
    """Return metric results for Mean, Median and Gaussian filters."""
    if original is None or noisy is None:
        raise ValueError("Original and noisy images are required.")

    if original.shape != noisy.shape:
        raise ValueError("Original and noisy images must have the same dimensions.")

    if kernel_size not in (3, 5, 7):
        raise ValueError("Kernel size must be 3, 5 or 7.")

    filtered_images = {
        "Mean": cv2.blur(noisy, (kernel_size, kernel_size)),
        "Median": cv2.medianBlur(noisy, kernel_size),
        "Gaussian": cv2.GaussianBlur(
            noisy, (kernel_size, kernel_size), 0
        ),
    }

    results = []
    for filter_name, filtered in filtered_images.items():
        results.append({
            "filter": filter_name,
            "mse": calculate_mse(original, filtered),
            "psnr": calculate_psnr(original, filtered),
            "ssim": calculate_ssim(original, filtered),
        })

    return results


def save_results_csv(results, output_path="output_images/performance_evaluation.csv"):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["Filter", "MSE", "PSNR (dB)", "SSIM"])
        for result in results:
            writer.writerow([
                result["filter"],
                result["mse"],
                result["psnr"],
                result["ssim"],
            ])

    return str(output)
