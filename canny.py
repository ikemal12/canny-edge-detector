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

# step 3: sobel operator!
K_x  = np.array([[-1, 0, 1],
                 [-2, 0, 2],
                 [-1, 0, 1]])

K_y = np.array([[-1, -2, -1],
                [0, 0, 0],
                [1, 2, 1]])

gray = grayscale(image)
blurred = convolve2d(gray, gaussian_kernel(5, sigma=1))
G_x = convolve2d(blurred, K_x)
G_y = convolve2d(blurred, K_y)

magnitude = np.sqrt(G_x**2 + G_y**2)
angle = np.degrees(np.arctan2(G_y, G_x))
angle[angle < 0] += 180

# non-maximum suppression
suppressed = np.zeros_like(magnitude, dtype=np.float64)

for i in range(1, magnitude.shape[0] - 1):
    for j in range(1, magnitude.shape[1] - 1):
        q = 255
        r = 255

        # angle 0
        if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
            q = magnitude[i, j + 1]
            r = magnitude[i, j - 1]
        # angle 45
        elif (22.5 <= angle[i, j] < 67.5):
            q = magnitude[i + 1, j - 1]
            r = magnitude[i - 1, j + 1]
        # angle 90
        elif (67.5 <= angle[i, j] < 112.5):
            q = magnitude[i + 1, j]
            r = magnitude[i - 1, j]
        # angle 135
        elif (112.5 <= angle[i, j] < 157.5):
            q = magnitude[i - 1, j - 1]
            r = magnitude[i + 1, j + 1]

        if (magnitude[i, j] >= q) and (magnitude[i, j] >= r):
            suppressed[i, j] = magnitude[i, j]
        else:
            suppressed[i, j] = 0


# double thresholding
high = suppressed.max() * 0.2
low = high * 0.4

for i, j in np.ndindex(suppressed.shape):
    if suppressed[i, j] >= high:
        suppressed[i, j] = 255
    elif suppressed[i, j] < low:
        suppressed[i, j] = 0
    else:
        suppressed[i, j] = 75

# hysteresis

q = []
for i, j in np.ndindex(suppressed.shape):
    if suppressed[i, j] == 255:
        q.append((i, j))

while q:
    i, j = q.pop(0)
    dr = [-1, 0, 1, -1, 1, -1, 0, 1]
    dc = [-1, -1, -1, 0, 0, 1, 1, 1]
    for k in range(8):
        r = i + dr[k]
        c = j + dc[k]
        if (0 <= r < suppressed.shape[0]) and (0 <= c < suppressed.shape[1]):
            if suppressed[r, c] == 75:
                suppressed[r, c] = 255
                q.append((r, c))

for i, j in np.ndindex(suppressed.shape):
    if suppressed[i, j] == 75:
        suppressed[i, j] = 0

result = suppressed.astype(np.uint8)
cv2.imwrite("images/result.jpg", result)
cv2.imshow("Canny Edge Detection", suppressed.astype(np.uint8))
cv2.waitKey(0)
cv2.destroyAllWindows()
