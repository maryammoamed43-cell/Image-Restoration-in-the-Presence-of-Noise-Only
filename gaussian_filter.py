"""Person 5: Gaussian filtering for image restoration."""
import cv2

KERNEL_SIZES = (3, 5, 7)


def apply_gaussian_filter(noisy_image, kernel_size, sigma_x=0):
    """Apply Gaussian blur to a non-empty grayscale noisy image."""
    if noisy_image is None or noisy_image.size == 0:
        raise ValueError("noisy_image must be a non-empty image")
    if not isinstance(kernel_size, int) or kernel_size not in KERNEL_SIZES:
        raise ValueError("kernel_size must be one of: 3, 5, or 7")
    if len(noisy_image.shape) != 2:
        raise ValueError("Gaussian Filter expects a grayscale image")
    return cv2.GaussianBlur(
        noisy_image,
        (kernel_size, kernel_size),
        sigmaX=sigma_x
    )


def apply_all_gaussian_filters(noisy_image):
    """Return a dictionary mapping each kernel size to its filtered image."""
    return {
        k: apply_gaussian_filter(noisy_image, k)
        for k in KERNEL_SIZES
    }
