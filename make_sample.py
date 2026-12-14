import cv2
import numpy as np
from pathlib import Path

out_path = Path("input_images/sample.jpg")
out_path.parent.mkdir(parents=True, exist_ok=True)

img = np.zeros((300, 450, 3), dtype=np.uint8)
img[:, :] = (45, 70, 110)
cv2.rectangle(img, (50, 50), (200, 220), (220, 140, 60), -1)
cv2.circle(img, (320, 150), 70, (80, 200, 160), -1)
cv2.putText(img, "TEST", (95, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

noise = np.random.normal(0, 18, img.shape).astype(np.int16)
noisy_img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

cv2.imwrite(str(out_path), noisy_img)
print("Done! Saved to:", out_path)
