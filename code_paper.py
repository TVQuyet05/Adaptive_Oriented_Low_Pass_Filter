import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

def low_pass_filter(image, sigma_x):
    """
    Apply a low-pass filter defined by h_h(x_o) = exp(-x_o^2 / (2 * sigma_x^2)).

    Parameters:
        image (np.ndarray): Input grayscale image.
        sigma_x (float): Standard deviation in the x_o direction.

    Returns:
        np.ndarray: Filtered image.
    """
    # Get image dimensions
    rows, cols = image.shape

    # Generate coordinate grids
    x = np.arange(-cols // 2, cols // 2)
    y = np.arange(-rows // 2, rows // 2)
    X, Y = np.meshgrid(x, y)

    # Compute radial distance (x_o)
    X_o = np.sqrt(X**2)  # Considering horizontal direction (x_o = x)

    # Apply the low-pass filter formula
    h_h = np.exp(-X_o**2 / (2 * sigma_x**2))

    # Normalize the filter
    h_h /= h_h.max()

    # Apply the filter in Fourier domain
    dft = np.fft.fft2(image)
    dft_shift = np.fft.fftshift(dft)
    filtered_dft = dft_shift * h_h

    # Inverse Fourier transform
    filtered_dft_shift = np.fft.ifftshift(filtered_dft)
    filtered_image = np.abs(np.fft.ifft2(filtered_dft_shift))

    return filtered_image

if __name__ == "__main__":
    img_path = "fingerprint.png"  # chỉnh đường dẫn nếu cần
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"File not found: {img_path}")

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Không thể đọc ảnh (kiểm tra định dạng / đường dẫn).")

    sigma_x = 15.0  # thay đổi để điều chỉnh băng thông low-pass
    filtered = low_pass_filter(img, sigma_x)

    # Chuẩn hoá và lưu kết quả
    filtered_uint8 = cv2.normalize(filtered, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out_path = "fingerprint_lowpass.png"
    cv2.imwrite(out_path, filtered_uint8)

    # Hiển thị bên cạnh ảnh gốc
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original")
    plt.axis("off")
    plt.imshow(img, cmap="gray")
    plt.subplot(1, 2, 2)
    plt.title(f"Low-pass (sigma_x={sigma_x})")
    plt.axis("off")
    plt.imshow(filtered_uint8, cmap="gray")
    plt.tight_layout()
    plt.show()
