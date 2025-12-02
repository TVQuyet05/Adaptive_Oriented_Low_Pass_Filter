import cv2
import numpy as np
import os
import argparse

def build_and_apply_gabor(img, ksize=21, sigma=4.0, lambd=10.0, gamma=0.5, psi=0, theta_deg=45.0):
    theta = np.deg2rad(theta_deg)
    kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi, ktype=cv2.CV_32F)
    # normalize kernel to unit L1 for stable response magnitude
    if np.sum(np.abs(kernel)) != 0:
        kernel = kernel / np.sum(np.abs(kernel))
    # apply filter in float, then normalize to 0-255 for display/save
    filtered_f = cv2.filter2D(img.astype(np.float32), cv2.CV_32F, kernel)
    filtered = cv2.normalize(filtered_f, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return kernel, filtered

def main():
    parser = argparse.ArgumentParser(description="Simple Gabor filter example")
    parser.add_argument("-i", "--image", default=r"d:/Opencv2/fingerprint.png", help="Input image path")
    parser.add_argument("-o", "--out", default=r"d:/Opencv2", help="Output directory")
    parser.add_argument("--ksize", type=int, default=7)
    parser.add_argument("--sigma", type=float, default=4.0)
    parser.add_argument("--lambd", type=float, default=10.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--psi", type=float, default=0)
    parser.add_argument("--theta", type=float, default=0.0, help="Orientation in degrees")
    args = parser.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot open image: {args.image}")

    os.makedirs(args.out, exist_ok=True)
    kernel, filtered = build_and_apply_gabor(img, ksize=args.ksize, sigma=args.sigma,
                                            lambd=args.lambd, gamma=args.gamma,
                                            psi=args.psi, theta_deg=args.theta)

    base = os.path.splitext(os.path.basename(args.image))[0]
    out_path = os.path.join(args.out, f"{base}_gabor.png")
    cv2.imwrite(out_path, filtered)

    cv2.imshow("Original", img)
    cv2.imshow("Gabor response", filtered)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()