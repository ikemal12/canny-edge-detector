import numpy as np
import cv2

image = cv2.imread("images/tesla.jpg")

# convert image to grayscale
def grayscale(image):
    gray = 0.299 * image[:, :, 2] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 0]
    return gray

# apply Gaussian blur to smooth image and reduce noise
def gaussian_kernel(size, sigma=1):
    radius = size // 2
    ax = np.linspace(-radius, radius, size)
    xx, yy = np.meshgrid(ax, ax)

    # 2d gaussian kernel
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = kernel / np.sum(kernel) # normalize
    return kernel

def convolve2d(image, kernel):
    pad = kernel.shape[0] // 2
    padded = np.pad(image, pad, mode="edge")
    output = np.zeros_like(image, dtype=np.float64)

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded[i:i + kernel.shape[0], j:j + kernel.shape[1]]
            output[i, j] = np.sum(region * kernel)
    return output

