import cv2
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog

def upload_image():
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
    )

    root.destroy()
    return path

def preprocess_image(path):
    image = cv2.imread(path)

    if image is None:
        print("Cannot load image")
        return None, None

    original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return original, gray

def display_images(original, gray):
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(gray, cmap="gray")
    plt.title("Grayscale Image")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    path = upload_image()

    if path:
        original, gray = preprocess_image(path)

        if original is not None:
            display_images(original, gray)
            
import cv2
import numpy as np

# Gaussian Noise
def add_gaussian_noise(image, mean=0, sigma=25):

    image = image.astype(np.float32)

    noise = np.random.normal(
        mean, sigma, image.shape
    )

    noisy_image = image + noise

    noisy_image = np.clip(
        noisy_image, 0, 255
    ).astype(np.uint8)

    return noisy_image


# Salt and Pepper Noise
def add_salt_pepper_noise(image, amount=0.05):

    noisy_image = image.copy()

    random_values = np.random.random(image.shape)

    noisy_image[random_values < amount / 2] = 0

    noisy_image[random_values > 1 - amount / 2] = 255

    return noisy_image


# Load Image
image = cv2.imread("noise.png", 0)

if image is None:
    print("Image not found!")
    exit()


# Gaussian Noise Levels
gaussian_low = add_gaussian_noise(image, sigma=10)
gaussian_medium = add_gaussian_noise(image, sigma=25)
gaussian_high = add_gaussian_noise(image, sigma=50)


# Salt and Pepper Noise Levels
sp_low = add_salt_pepper_noise(image, amount=0.02)
sp_medium = add_salt_pepper_noise(image, amount=0.05)
sp_high = add_salt_pepper_noise(image, amount=0.10)


# Save Images
cv2.imwrite("gaussian_low.png", gaussian_low)
cv2.imwrite("gaussian_medium.png", gaussian_medium)
cv2.imwrite("gaussian_high.png", gaussian_high)

cv2.imwrite("sp_low.png", sp_low)
cv2.imwrite("sp_medium.png", sp_medium)
cv2.imwrite("sp_high.png", sp_high)

print("Noise Addition Completed Successfully!")