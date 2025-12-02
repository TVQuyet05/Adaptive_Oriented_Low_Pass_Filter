import cv2
import numpy as np
import os
import argparse

def build_gabor_kernels(ksize=31, sigma=4.0, lambd=10.0, gamma=0.5, psi=0, n_orient=8):
    """Return list of Gabor kernels with different orientations."""
    kernels = []
    thetas = np.linspace(0, np.pi, n_orient, endpoint=False)
    for theta in thetas:
        kern = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi, ktype=cv2.CV_32F)
        # normalize kernel energy
        kern /= 1.5 * kern.sum() if kern.sum() != 0 else 1
        kernels.append(kern)
    return kernels

def apply_gabor_bank(img, kernels):
    """Apply each kernel and return list of filtered images."""
    responses = []
    for k in kernels:
        filtered = cv2.filter2D(img, cv2.CV_8UC3 if img.ndim==3 else cv2.CV_8U, k)
        responses.append(filtered)
    return responses

def visualize_and_save(responses, out_dir, base_name="gabor"):
    os.makedirs(out_dir, exist_ok=True)
    # show combined montage and save individual responses
    n = len(responses)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    h, w = responses[0].shape[:2]
    montage = np.zeros((rows * h, cols * w), dtype=responses[0].dtype)
    for i, resp in enumerate(responses):
        r = i // cols
        c = i % cols
        montage[r*h:(r+1)*h, c*w:(c+1)*w] = resp if resp.ndim==2 else cv2.cvtColor(resp, cv2.COLOR_BGR2GRAY)
        filename = os.path.join(out_dir, f"{base_name}_{i:02d}.png")
        cv2.imwrite(filename, resp)
    montage_path = os.path.join(out_dir, f"{base_name}_montage.png")
    cv2.imwrite(montage_path, montage)
    cv2.imshow("Gabor responses (montage)", montage)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="Apply Gabor filter bank to an image")
    parser.add_argument("--image", "-i", required=False, default=r"d:/Opencv2/fingerprint.png",
                        help="Path to input image (default: d:/Opencv2/fingerprint.png)")
    parser.add_argument("--out", "-o", default=r"d:/Opencv2/gabor_out", help="Output directory")
    parser.add_argument("--ksize", type=int, default=31)
    parser.add_argument("--sigma", type=float, default=4.0)
    parser.add_argument("--lambd", type=float, default=10.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--psi", type=float, default=0)
    parser.add_argument("--n_orient", type=int, default=8)
    args = parser.parse_args()

    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot open image: {args.image}")

    kernels = build_gabor_kernels(ksize=args.ksize, sigma=args.sigma,
                                  lambd=args.lambd, gamma=args.gamma,
                                  psi=args.psi, n_orient=args.n_orient)
    responses = apply_gabor_bank(img, kernels)
    visualize_and_save(responses, args.out, base_name=os.path.splitext(os.path.basename(args.image))[0])

if __name__ == "__main__":
    main()