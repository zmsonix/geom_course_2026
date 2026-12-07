import numpy as np
import matplotlib.pyplot as plt
from blur import box_blur

def main():
    image = np.zeros((80, 80), dtype=np.uint8)
    for i in range(0, 80, 10):
        for j in range(0, 80, 10):
            if (i // 10 + j // 10) % 2 == 0:
                image[i:i+10, j:j+10] = 255

    blurred_k3 = box_blur(image, kernel_size=3, mode="edge")
    blurred_k9 = box_blur(image, kernel_size=9, mode="zero")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("исходное")
    
    axes[1].imshow(blurred_k3, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Blur k=3 (edge)")
    
    axes[2].imshow(blurred_k9, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Blur k=9 (zero)")

    plt.show()

if __name__ == "__main__":
    main()