# Image Restoration in the Presence of Noise Only

A Python-based image restoration project that simulates image noise, applies denoising and contrast-enhancement techniques, and evaluates restoration quality using image-quality metrics. The project includes a desktop GUI and a separate batch-processing pipeline for experiments.

## Overview

Digital images can be affected by noise during acquisition, storage, or transmission. Noise changes pixel intensities, reduces visual clarity, and may hide important details.

This project explores two common noise models—**Gaussian noise** and **Salt-and-Pepper noise**—and compares three spatial filters:

- **Mean Filter:** replaces each pixel with the average of its neighborhood.
- **Median Filter:** replaces each pixel with the median neighborhood value; particularly useful for impulse (Salt-and-Pepper) noise.
- **Gaussian Filter:** applies a weighted average that gives more weight to nearby pixels.

The project also includes **Histogram Equalization** to improve image contrast. It is a contrast-enhancement operation, not a denoising filter.

## Features

- Load images from the computer (`PNG`, `JPG/JPEG`, `BMP`; the preprocessing module also supports `TIF/TIFF`).
- Display original, noisy, and restored images in a desktop interface.
- Add Gaussian or Salt-and-Pepper noise.
- Apply Mean, Median, or Gaussian filtering.
- Apply Histogram Equalization.
- Test `3×3`, `5×5`, and `7×7` filter kernels.
- Calculate and display **MSE** and **PSNR** for the current restored image.
- Compare Mean, Median, and Gaussian filters using **MSE**, **PSNR**, and **SSIM**.
- Save restored images and export evaluation results to a CSV file.
- Run a batch experiment that generates multiple noise levels and filter comparisons.

## Technologies and Libraries

| Technology / Library | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV (`opencv-python`) | Image loading, color conversion, noise processing, filtering, and saving |
| NumPy | Pixel-array operations and random noise generation |
| CustomTkinter | Desktop graphical user interface |
| Pillow (`PIL`) | Displaying image previews in the GUI |
| Matplotlib | Plotting image and histogram comparisons in the experiment scripts |
| scikit-image | Structural Similarity (SSIM) calculation |
| Tkinter (`tkinter`, `filedialog`, `messagebox`) | Native file dialogs and standard GUI utilities; included with many Python installations |

## Project Structure

```text
Image-Restoration-in-the-Presence-of-Noise-Only/
│
├── app.py                         # Main CustomTkinter desktop application
├── main.py                        # Batch image-processing experiment
├── restorer_engine.py             # Core GUI image-processing functions
├── preprocessing.py               # Image loading and grayscale preprocessing
├── noise_addition.py              # Gaussian and Salt-and-Pepper noise generation
├── mean_filter.py                 # Mean filter implementation
├── median_filter.py               # Median filter implementation
├── gaussian_filter.py             # Gaussian filter implementation
├── histogram.py                   # Histogram Equalization and histogram display
├── performance_evaluation.py      # MSE, PSNR, SSIM, and CSV export
├── original_person1_person2.py    # Earlier/combined preprocessing and noise script
├── make_sample.py                 # Generates a sample image at input_images/sample.jpg
│
├── data/
│   ├── DATA_INFO.txt
│   └── ...                        # Supplied sample/noisy images and related data
│
├── outputs/
│   ├── noisy_images/
│   ├── mean_filter_results/
│   ├── median_filter_results/
│   ├── gaussian_filter_results/
│   └── ...                        # Saved batch experiment images and comparisons
│
├── output_images/
│   └── ...                        # Saved evaluation CSV and comparison images
│
├── REPORTS/
│   └── REPORT.txt                 # Project notes and experiment summary
│
├── requirements.txt
└── README.md
```

> Generated folders and image files may appear only after running the relevant scripts. The exact contents can vary depending on the supplied project files and the images processed.

## Installation

### 1. Install Python

Install Python 3.10 or later. During installation on Windows, enable **Add Python to PATH**.

### 2. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Image-Restoration-in-the-Presence-of-Noise-Only
```

### 3. (Recommended) Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Tkinter is part of the standard Python distribution on many Windows and macOS installations. On some Linux distributions, it may need to be installed separately through the operating system package manager.

## How to Run

### Option 1: Launch the desktop application

From the repository root, run:

```bash
python app.py
```

In the application:

1. Click **Open Image** and choose an image.
2. Choose **Gaussian Noise** or **Salt & Pepper Noise**.
3. Click **Add Noise**.
4. Select a filter: **Mean Filter**, **Median Filter**, **Gaussian Filter**, or **Histogram Equalization**.
5. Select a kernel size (`3`, `5`, or `7`) for the spatial filters.
6. Click **Apply Filter** to view the restored/enhanced result.
7. Click **Performance Evaluation** to compare Mean, Median, and Gaussian filtering.
8. Click **Save Result** to save the current output.
9. Click **Reset** to start again with another image.

The GUI currently uses fixed noise settings in `app.py`: Gaussian noise with `sigma=25` and Salt-and-Pepper noise with `amount=0.04`. The GUI does not currently expose a noise-strength control.

### Option 2: Run the batch experiment

The batch pipeline converts the selected image to grayscale, creates six noisy versions, and applies all three filters using `3×3`, `5×5`, and `7×7` kernels.

Run with a file picker:

```bash
python main.py
```

Or provide an image path:

```bash
python main.py data/noise.png
```

The pipeline saves the grayscale preview, noisy images, filtered images, and comparison figures under the `outputs/` directory.

The six predefined noise cases are:

| Noise type | Level | Parameter |
|---|---|---:|
| Gaussian | Low | `sigma = 10` |
| Gaussian | Medium | `sigma = 25` |
| Gaussian | High | `sigma = 50` |
| Salt-and-Pepper | Low | `amount = 0.02` |
| Salt-and-Pepper | Medium | `amount = 0.05` |
| Salt-and-Pepper | High | `amount = 0.10` |

### Option 3: Run Histogram Equalization separately

```bash
python histogram.py
```

The script asks for an image path, displays the original and equalized grayscale images with their histograms, and saves the enhanced image as `enhanced_image.jpg`.

### Optional: Generate a sample image

```bash
python make_sample.py
```

This creates a synthetic sample image at `input_images/sample.jpg`.

## Image Quality Metrics

The project implements the following metrics:

- **MSE (Mean Squared Error):** measures the average squared pixel difference between a reference image and a processed image. Lower values indicate less error.
- **PSNR (Peak Signal-to-Noise Ratio):** expresses reconstruction quality in decibels (dB). Higher values generally indicate a closer match to the reference.
- **SSIM (Structural Similarity Index):** compares structural similarity, taking luminance, contrast, and structure into account. Values closer to `1` indicate greater similarity.

The GUI displays MSE and PSNR for the currently selected restored image. The **Performance Evaluation** window compares Mean, Median, and Gaussian filters and includes MSE, PSNR, and SSIM. The evaluation table is saved to:

```text
output_images/performance_evaluation.csv
```

### Important evaluation note

The evaluation code uses the image loaded by the user as the reference and compares it with filtered versions of the noisy image. For a meaningful denoising benchmark, the reference image should be a clean, noise-free original. If the loaded image is already noisy, the metric values describe similarity to that input rather than recovery against a known clean ground truth.

## Notes About the Current Implementation

- The GUI (`app.py` and `restorer_engine.py`) processes color images.
- The batch pipeline (`main.py` and the individual filter modules) converts input images to grayscale before adding noise and applying filters.
- Histogram Equalization improves contrast; it should not be interpreted as a noise-removal method.
- The batch pipeline tests multiple predefined noise levels. The GUI currently uses one fixed setting for each noise type.
- The GUI's filter comparison evaluates Mean, Median, and Gaussian filters. Histogram Equalization is available as a selectable operation but is not included in that three-filter evaluation table.

## Outputs

Depending on which entry point is run, output files are written to:

- `outputs/` — batch-generated grayscale, noisy, filtered, and comparison images.
- `output_images/` — GUI/evaluation-related output files, including the performance evaluation CSV.

## Troubleshooting

- **`ModuleNotFoundError`:** activate the virtual environment and run `python -m pip install -r requirements.txt`.
- **Tkinter is unavailable:** install the Tkinter package for your operating system/Python distribution.
- **Image cannot be opened:** check that the file exists and uses a supported image format.
- **GUI does not appear:** run the command from a desktop session with graphical display support.

## Project Goal

The goal is to study how different denoising filters behave under different noise conditions, compare their results visually and numerically, and understand which technique is more suitable for each noise type.

---

**Project Title:** Image Restoration in the Presence of Noise Only
