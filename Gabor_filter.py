import cv2
import numpy as np
from scipy.ndimage import convolve


# ---------------------------------------------------------
# 1. Estimate orientation field (gradient-based)
# ---------------------------------------------------------
def estimate_orientation(img, block_size=16):
    rows, cols = img.shape
    Gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    Gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    orientation = np.zeros((rows, cols))

    for i in range(0, rows - block_size, block_size):
        for j in range(0, cols - block_size, block_size):
            block_gx = Gx[i:i+block_size, j:j+block_size]
            block_gy = Gy[i:i+block_size, j:j+block_size]

            Vx = np.sum(2 * block_gx * block_gy)
            Vy = np.sum(block_gx**2 - block_gy**2)

            theta = 0.5 * np.arctan2(Vx, Vy)
            orientation[i:i+block_size, j:j+block_size] = theta

    return orientation


# ---------------------------------------------------------
# 2. Estimate ridge frequency (simple local FFT method)
# ---------------------------------------------------------
def estimate_ridge_frequency(img, block_size=16):
    rows, cols = img.shape
    freq = np.zeros((rows, cols))

    for i in range(0, rows - block_size, block_size):
        for j in range(0, cols - block_size, block_size):

            block = img[i:i+block_size, j:j+block_size]
            row_mean = np.mean(block, axis=0)
            f = np.fft.fft(row_mean)
            fshift = np.abs(f[1:len(f)//2])

            idx = np.argmax(fshift)
            frequency = idx / block_size

            freq[i:i+block_size, j:j+block_size] = frequency

    return freq


# ---------------------------------------------------------
# 3. Create Gabor kernel
# ---------------------------------------------------------
def gabor_kernel(theta, freq, ksize=11):
    sigma = 4
    lambd = 1 / (freq + 1e-5)
    gamma = 0.5
    psi = 0

    return cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi)


# ---------------------------------------------------------
# 4. Apply Gabor block-wise
# ---------------------------------------------------------
def apply_gabor(img, orientation, freq, block_size=16):
    rows, cols = img.shape
    enhanced = np.zeros_like(img, dtype=np.float32)

    for i in range(0, rows - block_size, block_size):
        for j in range(0, cols - block_size, block_size):

            theta = orientation[i, j]
            f = freq[i, j]

            kernel = gabor_kernel(theta, f)

            block = img[i:i+block_size, j:j+block_size]
            filtered = convolve(block, kernel)

            enhanced[i:i+block_size, j:j+block_size] = filtered

    return enhanced


# ---------------------------------------------------------
# 5. Run full pipeline
# ---------------------------------------------------------
img = cv2.imread("fingerprint.png", cv2.IMREAD_GRAYSCALE)

orientation = estimate_orientation(img)
frequency   = estimate_ridge_frequency(img)

enhanced = apply_gabor(img, orientation, frequency)
enhanced_norm = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

cv2.imwrite("enhanced.png", enhanced_norm)
