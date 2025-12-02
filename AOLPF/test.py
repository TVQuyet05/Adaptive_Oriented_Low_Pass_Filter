import sys
import os
import cv2
import numpy as np

# ensure local AOLPF module is importable
aolpf_dir = r"d:/Opencv2/AOLPF"
if aolpf_dir not in sys.path:
    sys.path.insert(0, aolpf_dir)

INPUT = r"d:/Opencv2/fingerprint.png"
OUT = r"d:/Opencv2/fingerprint_aolpf.png"
FALLBACK_OUT = r"d:/Opencv2/fingerprint_gabor_fallback.png"

# load image (grayscale)
img = cv2.imread(INPUT, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError(f"Input not found: {INPUT}")

try:
    import filter_AOLPF as aolpf_mod
    Enhancer = aolpf_mod.FingerprintImageEnhancer
    enh = Enhancer()
    # attempt AOLPF enhancement (may raise NotImplementedError if helper stubs not implemented)
    binim = enh.enhance(img, resize=False, invert_output=False, use_aolpf=True)

    # convert boolean/float to uint8 for saving/display
    if isinstance(binim, np.ndarray):
        if binim.dtype == np.bool_:
            out = (binim.astype(np.uint8) * 255)
        else:
            out = cv2.normalize(binim.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    else:
        raise RuntimeError("enhancer.enhance returned unexpected type")

    cv2.imwrite(OUT, out)
    print(f"AOLPF output saved: {OUT}")

except NotImplementedError as e:
    print("AOLPF helper methods not implemented in filter_AOLPF.py – running Gabor fallback.")
    # Simple Gabor bank fallback: combine max response across orientations
    def build_gabor_kernels(ksize=31, sigma=4.0, lambd=10.0, gamma=0.5, psi=0, n_orient=8):
        kernels = []
        thetas = np.linspace(0, np.pi, n_orient, endpoint=False)
        for theta in thetas:
            k = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi, ktype=cv2.CV_32F)
            k /= np.sum(np.abs(k)) if np.sum(np.abs(k)) != 0 else 1
            kernels.append(k)
        return kernels

    kernels = build_gabor_kernels(ksize=21, sigma=4.0, lambd=10.0, gamma=0.5, psi=0, n_orient=12)
    responses = [cv2.filter2D(img.astype(np.float32), cv2.CV_32F, k) for k in kernels]
    # take absolute and max across orientations, normalize and save
    resp_max = np.max(np.abs(np.stack(responses, axis=0)), axis=0)
    out = cv2.normalize(resp_max, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(FALLBACK_OUT, out)
    print(f"Fallback Gabor output saved: {FALLBACK_OUT}")

except Exception as e:
    print("Error running AOLPF:", str(e))
    raise