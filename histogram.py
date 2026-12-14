
import cv2
import numpy as np
import matplotlib.pyplot as plt


# 1. Histogram Equalization
def histogram_equalization(image):

    if image is None:
        raise ValueError("Image is empty!")

    # Convert image to grayscale if needed
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Ensure image is uint8
    image = image.astype(np.uint8)

    # Apply Histogram Equalization
    enhanced_image = cv2.equalizeHist(image)

    return enhanced_image


# 2. Display Original and Enhanced Images
def show_comparison(original, enhanced):

    plt.figure(figsize=(12, 5))

    # Original Image
    plt.subplot(2, 2, 1)
    plt.imshow(original, cmap='gray')
    plt.title("Original Image")
    plt.axis("off")

    # Enhanced Image
    plt.subplot(2, 2, 2)
    plt.imshow(enhanced, cmap='gray')
    plt.title("Histogram Equalized Image")
    plt.axis("off")

    # Original Histogram
    plt.subplot(2, 2, 3)
    plt.hist(original.ravel(), bins=256, range=[0, 256])
    plt.title("Original Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")

    # Enhanced Histogram
    plt.subplot(2, 2, 4)
    plt.hist(enhanced.ravel(), bins=256, range=[0, 256])
    plt.title("Enhanced Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.show()


# 3. Save Enhanced Image
def save_result(enhanced, output_path="enhanced_image.jpg"):

    cv2.imwrite(output_path, enhanced)
    print("Enhanced image saved successfully!")


# 4. Main Function (Testing)
if __name__ == "__main__":

    image_path = input("Enter image path: ")

    # Read original image
    original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if original is None:
        print("Error: Could not load image!")
    else:

        # Apply Histogram Equalization
        enhanced = histogram_equalization(original)

        # Display results
        show_comparison(original, enhanced)

        # Save result
        save_result(enhanced)

        print("Histogram Equalization completed!")

