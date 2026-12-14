
from pathlib import Path
import cv2
import numpy as np


# 1. Load Image
def load_image(image_path: str) -> np.ndarray:
    data = np.fromfile(image_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    return img


# 2. Save Image
def save_image(image: np.ndarray, output_path: str) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ext = out.suffix if out.suffix else ".png"
    success, encoded = cv2.imencode(ext, image)

    if not success:
        raise IOError(f"Cannot save image: {output_path}")

    encoded.tofile(str(out))


# 3. Add Gaussian Noise
def add_gaussian_noise(img: np.ndarray, mean=0, sigma=25):
    noise = np.random.normal(mean, sigma, img.shape)
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


# 4. Add Salt & Pepper Noise
def add_salt_pepper_noise(img: np.ndarray, amount=0.04):
    noisy = img.copy()
    total_pixels = img.shape[0] * img.shape[1]

    number = int(total_pixels * amount)
    indices = np.random.choice(total_pixels, number, replace=False)

    flat = noisy.reshape(-1, 3)
    flat[indices[:number // 2]] = 255
    flat[indices[number // 2:]] = 0

    return noisy


# 5. Mean Filter
def mean_filter(img: np.ndarray, kernel_size=3):
    return cv2.blur(img, (kernel_size, kernel_size))


# 6. Median Filter
def median_filter(img: np.ndarray, kernel_size=3):
    return cv2.medianBlur(img, kernel_size)


# 7. Gaussian Filter
def gaussian_filter(img: np.ndarray, kernel_size=3):
    return cv2.GaussianBlur(
        img,
        (kernel_size, kernel_size),
        0
    )


# 8. Histogram Equalization
def histogram_equalization(img: np.ndarray):
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    equalized_y = cv2.equalizeHist(y)

    result = cv2.merge((equalized_y, cr, cb))
    return cv2.cvtColor(result, cv2.COLOR_YCrCb2BGR)


# 9. Apply Selected Filter
def apply_filter(img: np.ndarray, filter_name: str, kernel_size=3):

    if filter_name == "Mean Filter":
        return mean_filter(img, kernel_size)

    elif filter_name == "Median Filter":
        return median_filter(img, kernel_size)

    elif filter_name == "Gaussian Filter":
        return gaussian_filter(img, kernel_size)

    elif filter_name == "Histogram Equalization":
        return histogram_equalization(img)

    else:
        raise ValueError(f"Unknown filter: {filter_name}")


# 10. Calculate MSE
def calculate_mse(original: np.ndarray, restored: np.ndarray):
    original = original.astype(np.float64)
    restored = restored.astype(np.float64)

    return float(np.mean((original - restored) ** 2))


# 11. Calculate PSNR
def calculate_psnr(original: np.ndarray, restored: np.ndarray):

    mse = calculate_mse(original, restored)

    if mse == 0:
        return float("inf")

    return float(10 * np.log10((255 ** 2) / mse))


# 12. Build Side By Side
def build_side_by_side(original, noisy, restored):

    images = [original, noisy, restored]

    target_height = min(img.shape[0] for img in images)
    resized = []

    for img in images:
        h, w = img.shape[:2]
        new_width = int(w * target_height / h)

        resized.append(
            cv2.resize(
                img,
                (new_width, target_height),
                interpolation=cv2.INTER_AREA
            )
        )

    divider = np.full((target_height, 4, 3), 220, dtype=np.uint8)

    return np.hstack((
        resized[0],
        divider,
        resized[1],
        divider,
        resized[2]
    ))
