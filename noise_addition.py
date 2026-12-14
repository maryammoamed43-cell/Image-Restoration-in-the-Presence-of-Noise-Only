"""Person 2: Gaussian and Salt-and-Pepper noise generation."""
import numpy as np


def add_gaussian_noise(image, mean=0.0, sigma=25.0, seed=None):
    """Add Gaussian noise to a grayscale image; sigma controls its strength."""
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float32) + rng.normal(mean, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image, amount=0.05, seed=None):
    """Add salt-and-pepper noise; amount is the total affected-pixel fraction."""
    if not 0 <= amount <= 1:
        raise ValueError("amount must be between 0 and 1")
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    random_values = rng.random(image.shape)
    noisy[random_values < amount / 2] = 0
    noisy[random_values > 1 - amount / 2] = 255
    return noisy


def generate_noise_versions(gray_image, seed=42):
    """Return dictionary containing the same six levels used in the supplied work."""
    return {
        "gaussian_low": add_gaussian_noise(gray_image, sigma=10, seed=seed),
        "gaussian_medium": add_gaussian_noise(gray_image, sigma=25, seed=seed + 1),
        "gaussian_high": add_gaussian_noise(gray_image, sigma=50, seed=seed + 2),
        "sp_low": add_salt_pepper_noise(gray_image, amount=0.02, seed=seed + 3),
        "sp_medium": add_salt_pepper_noise(gray_image, amount=0.05, seed=seed + 4),
        "sp_high": add_salt_pepper_noise(gray_image, amount=0.10, seed=seed + 5),
    }
