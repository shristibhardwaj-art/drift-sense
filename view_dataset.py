import cv2
import matplotlib.pyplot as plt

ref = cv2.imread(
    "data/train/reference/00000.png",
    cv2.IMREAD_GRAYSCALE
)

search = cv2.imread(
    "data/train/search/00000.png",
    cv2.IMREAD_GRAYSCALE
)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(ref, cmap="gray")
plt.title("Reference 100 x 100")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(search, cmap="gray")
plt.title("Search 1000 x 1000")
plt.axis("off")

plt.show()