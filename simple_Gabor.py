import fingerprint_enhancer								# Load the library
import cv2
import numpy as np
import os

img_path = 'fingerprint_gabor.png'
img = cv2.imread(img_path, 0)						# read input image
out = fingerprint_enhancer.enhance_fingerprint(img)		# enhance the fingerprint image

# convert boolean mask to uint8 if needed (imshow requires uint8/float)
if isinstance(out, np.ndarray) and out.dtype == np.bool_:
    out = (out.astype(np.uint8) * 255)

# optional: ensure dtype is displayable
if isinstance(out, np.ndarray) and out.dtype != np.uint8:
    out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# invert black/white
inverted = cv2.bitwise_not(out)  # same as 255 - out for uint8

# save inverted image next to input
base = os.path.splitext(os.path.basename(img_path))[0]
save_path = os.path.join(os.path.dirname(img_path) or '.', f"{base}_enhanced_inverted.png")
cv2.imwrite(save_path, inverted)

cv2.imshow('enhanced_image_inverted', inverted)		# display the inverted result
cv2.waitKey(0)											# hold the display window