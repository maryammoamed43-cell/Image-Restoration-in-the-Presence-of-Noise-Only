"""Person 3: Mean (average) filtering."""
import cv2

KERNEL_SIZES = (3, 5, 7)

def apply_mean_filter(noisy_image, kernel_size):
    """Apply a square mean filter. Kernel size must be a positive odd integer."""
    if not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    return cv2.blur(noisy_image, (kernel_size, kernel_size))

def apply_all_mean_filters(noisy_image):
    """Return a dictionary mapping kernel size to filtered grayscale image."""
    return {k: apply_mean_filter(noisy_image, k) for k in KERNEL_SIZES}
