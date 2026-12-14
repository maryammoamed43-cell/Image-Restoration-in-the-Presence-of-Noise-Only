"""Person 4: Median filtering for image restoration."""
import cv2

KERNEL_SIZES = (3, 5, 7)


def apply_median_filter(noisy_image, kernel_size):
    """Apply a square median filter to a grayscale noisy image."""
    if noisy_image is None or noisy_image.size == 0:
        raise ValueError("noisy_image must be a non-empty image")
    if not isinstance(kernel_size, int) or kernel_size not in KERNEL_SIZES:
        raise ValueError("kernel_size must be one of: 3, 5, or 7")
    if len(noisy_image.shape) != 2:
        raise ValueError("Median Filter expects a grayscale image")
    return cv2.medianBlur(noisy_image, kernel_size)


def apply_all_median_filters(noisy_image):
    """Return a dictionary mapping each kernel size to its filtered image."""
    return {k: apply_median_filter(noisy_image, k) for k in KERNEL_SIZES}
