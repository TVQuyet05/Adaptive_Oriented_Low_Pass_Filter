import os
import math
import cv2
import numpy as np
from scipy import ndimage, signal

# CÁC THAM SỐ CỦA AOLPF ĐƯỢC CHỈ ĐỊNH TRONG BÀI BÁO 
# delta_x và delta_y đều bằng 4.0
DELTA_X_AOLPF = 4.0
DELTA_Y_AOLPF = 4.0
FILTER_HEIGHT_FIXED = 11


class FingerprintImageEnhancer:
    """Fingerprint Enhancer Object (AOLPF variant)."""

    def __init__(
        self,
        ridge_segment_blksze=16,
        ridge_segment_thresh=0.1,
        gradient_sigma=1,
        block_sigma=7,
        orient_smooth_sigma=7,
        ridge_freq_blksze=38,
        ridge_freq_windsze=5,
        min_wave_length=5,
        max_wave_length=15,
        relative_scale_factor_x=0.65,
        relative_scale_factor_y=0.65,
        angle_inc=3.0,
        ridge_filter_thresh=-3,
    ):
        # same params as original implementation (kept for compatibility)
        self.ridge_segment_blksze = ridge_segment_blksze
        self.ridge_segment_thresh = ridge_segment_thresh
        self.gradient_sigma = gradient_sigma
        self.block_sigma = block_sigma
        self.orient_smooth_sigma = orient_smooth_sigma
        self.ridge_freq_blksze = ridge_freq_blksze
        self.ridge_freq_windsze = ridge_freq_windsze
        self.min_wave_length = min_wave_length
        self.max_wave_length = max_wave_length
        self.relative_scale_factor_x = relative_scale_factor_x
        self.relative_scale_factor_y = relative_scale_factor_y
        self.angle_inc = angle_inc
        self.ridge_filter_thresh = ridge_filter_thresh

        # placeholders that should be computed by upstream methods
        self._mask = None
        self._normim = None
        self._orientim = None
        self._mean_freq = None
        self._median_freq = None
        self._freq = None
        self._freqim = None
        self._binim = None

    # NOTE: Helper functions __normalise, __ridge_segment, __ridge_orient, __ridge_freq, __frequest
    # are intentionally not re-implemented here. They should be copied from the original
    # fingerprint_image_enhancer implementation and will populate:
    #   self._normim, self._orientim, self._freq, self._mask
    #
    # The following method implements the AOLPF filtering core (replaces Gabor kernel).

    def __aolpf_filter(self):
        """
        Apply Adaptive Orientation Low-Pass Filter (AOLPF).
        Produces boolean binarized result self._binim similar to original ridge_filter.
        """
        if self._normim is None or self._orientim is None or self._freq is None:
            raise RuntimeError("Required fields (_normim, _orientim, _freq) are not computed")

        norm_im = np.double(self._normim)
        rows, cols = norm_im.shape
        newim = np.zeros((rows, cols))

        # collect distinct frequencies (rounded) to reduce kernels
        freq_1d = np.reshape(self._freq, (1, rows * cols))
        ind = np.where(freq_1d > 0)
        ind = np.array(ind)
        ind = ind[1, :]
        non_zero_elems_in_freq = freq_1d[0][ind] if ind.size > 0 else np.array([])
        non_zero_elems_in_freq = np.double(np.round((non_zero_elems_in_freq * 100))) / 100
        if non_zero_elems_in_freq.size == 0:
            # nothing to filter
            self._binim = newim < self.ridge_filter_thresh
            return

        unfreq = np.unique(non_zero_elems_in_freq)

        # fixed gaussian params according to paper
        sigmax = DELTA_X_AOLPF
        sigmay = DELTA_Y_AOLPF

        # vertical size is fixed (half-size)
        sze_y = int((FILTER_HEIGHT_FIXED - 1) // 2)

        aolpf_kernels = {}

        angle_inc_rad = self.angle_inc * np.pi / 180.0
        angle_range = int(180 / self.angle_inc)

        # build base kernels for each frequency (no cosine term)
        for f_val in unfreq:
            if f_val <= 0:
                continue
            # wavelength and adaptive horizontal window: 2/(3*f)
            wave_length = 1.0 / f_val
            filter_size_x = np.ceil(2.0 * wave_length / 3.0)
            # convert to half-size (sze_x) so kernel will be (2*sze+1)
            sze_x = int(np.ceil((filter_size_x - 1) / 2.0))
            sze = max(sze_x, sze_y)
            # create meshgrid sized (2*sze+1)
            xs = np.linspace(-sze, sze, 2 * sze + 1)
            ys = np.linspace(-sze, sze, 2 * sze + 1)
            mesh_x, mesh_y = np.meshgrid(xs, ys)

            # AOLPF base kernel: separable Gaussian (no cosine)
            ref_kernel = np.exp(-0.5 * ((mesh_x ** 2) / (sigmax ** 2) + (mesh_y ** 2) / (sigmay ** 2)))
            ref_kernel = ref_kernel / np.sum(ref_kernel)

            # rotate kernels for each orientation index
            rotated_filters = {}
            for filter_idx in range(0, angle_range):
                angle_deg = (filter_idx * self.angle_inc + 90)  # orientation along ridges +90
                rot_filt = ndimage.rotate(ref_kernel, -angle_deg, reshape=False, order=3, mode='nearest')
                rotated_filters[filter_idx] = rot_filt
            aolpf_kernels[f_val] = (rotated_filters, sze)

        # determine valid pixels (avoid borders)
        maxsze = max((v[1] for v in aolpf_kernels.values())) if aolpf_kernels else 0
        temp = self._freq > 0
        validr, validc = np.where(temp)

        temp1 = validr > maxsze
        temp2 = validr < rows - maxsze
        temp3 = validc > maxsze
        temp4 = validc < cols - maxsze
        final_temp = temp1 & temp2 & temp3 & temp4
        finalind = np.where(final_temp)

        # convert orientations to index
        maxorientindex = np.round(180 / self.angle_inc)
        orientindex = np.round(self._orientim / np.pi * 180 / self.angle_inc)
        # wrap indices to 1..maxorientindex
        orientindex = np.where(orientindex < 1, orientindex + maxorientindex, orientindex)
        orientindex = np.where(orientindex > maxorientindex, orientindex - maxorientindex, orientindex)

        # iterate valid indices and convolve with corresponding rotated AOLPF kernel
        _, finalind_cols = np.shape(finalind)
        for k in range(finalind_cols):
            cur_r = validr[finalind[0][k]]
            cur_c = validc[finalind[0][k]]
            # rounded frequency value
            current_f_val = np.round((self._freq[cur_r][cur_c] * 100)) / 100.0
            orient_idx = int(orientindex[cur_r][cur_c]) - 1  # zero-based index

            # find kernel for this frequency (if available)
            if current_f_val in aolpf_kernels:
                rotated_filters, sze = aolpf_kernels[current_f_val]
                kernel = rotated_filters.get(orient_idx)
                if kernel is None:
                    # fallback: use nearest orientation available
                    kernel = list(rotated_filters.values())[0]
                img_block = norm_im[cur_r - sze : cur_r + sze + 1, cur_c - sze : cur_c + sze + 1]
                newim[cur_r][cur_c] = np.sum(img_block * kernel)
            else:
                # fallback: keep original normalized intensity
                newim[cur_r][cur_c] = norm_im[cur_r][cur_c]

        # binarize result similar to original implementation
        self._binim = newim < self.ridge_filter_thresh

    # The public enhance method can call existing preprocessing then use AOLPF
    def enhance(self, img: np.ndarray, resize: bool = True, invert_output=False, use_aolpf=True) -> np.ndarray:
        """
        High-level enhancement entry point.
        Note: __ridge_segment, __ridge_orient, __ridge_freq must be provided (copied from original implementation).
        """
        # The following three helper methods must be available on this class:
        #   __ridge_segment(img), __ridge_orient(), __ridge_freq()
        # They populate _normim, _orientim, _freq and _mask.
        if resize:
            rows, cols = np.shape(img)
            aspect_ratio = np.double(rows) / np.double(cols)
            new_rows = 350
            new_cols = new_rows / aspect_ratio
            img = cv2.resize(img, (int(new_cols), int(new_rows)))

        # call preprocessing methods (implementations expected from original file)
        self.__ridge_segment(img)
        self.__ridge_orient()
        self.__ridge_freq()

        if use_aolpf:
            self.__aolpf_filter()
        else:
            # if the Gabor filter implementation is available replace with call
            self.__ridge_filter()

        if invert_output:
            # toggle boolean mask
            self._binim ^= True
        return self._binim

    # Placeholder stubs for compatibility - copy full implementations from original file
    def __normalise(self, img):
        # Delegate to original implementation if available in package fingerprint_enhancer
        try:
            from fingerprint_enhancer.fingerprint_image_enhancer import FingerprintImageEnhancer as OrigEnhancer
        except Exception as e:
            raise ImportError("Original enhancer not importable; copy __normalise implementation from original file.") from e
        orig = OrigEnhancer()
        # call private method on original instance (name-mangled)
        norm = orig._FingerprintImageEnhancer__normalise(img)
        # copy result/state
        self._normim = getattr(orig, "_normim", norm)
        return self._normim

    def __ridge_segment(self, img):
        try:
            from fingerprint_enhancer.fingerprint_image_enhancer import FingerprintImageEnhancer as OrigEnhancer
        except Exception as e:
            raise ImportError("Original enhancer not importable; copy __ridge_segment implementation from original file.") from e
        orig = OrigEnhancer()
        # run original segmentation which should populate orig._mask and orig._normim
        orig._FingerprintImageEnhancer__ridge_segment(img)
        self._mask = getattr(orig, "_mask", None)
        self._normim = getattr(orig, "_normim", None)
        return self._mask

    def __ridge_orient(self):
        try:
            from fingerprint_enhancer.fingerprint_image_enhancer import FingerprintImageEnhancer as OrigEnhancer
        except Exception as e:
            raise ImportError("Original enhancer not importable; copy __ridge_orient implementation from original file.") from e
        orig = OrigEnhancer()
        # rely on original methods that compute orientation (they may expect state set by __ridge_segment)
        # attempt to reuse original by feeding it our _normim/_mask if present
        if self._normim is not None:
            orig._normim = self._normim
        if self._mask is not None:
            orig._mask = self._mask
        orig._FingerprintImageEnhancer__ridge_orient()
        self._orientim = getattr(orig, "_orientim", None)
        return self._orientim

    def __ridge_freq(self):
        try:
            from fingerprint_enhancer.fingerprint_image_enhancer import FingerprintImageEnhancer as OrigEnhancer
        except Exception as e:
            raise ImportError("Original enhancer not importable; copy __ridge_freq implementation from original file.") from e
        orig = OrigEnhancer()
        # hand over computed orientation/mask/normim if available
        if self._normim is not None:
            orig._normim = self._normim
        if self._mask is not None:
            orig._mask = self._mask
        if self._orientim is not None:
            orig._orientim = self._orientim
        orig._FingerprintImageEnhancer__ridge_freq()
        self._freq = getattr(orig, "_freq", None)
        self._freqim = getattr(orig, "_freqim", None)
        self._mean_freq = getattr(orig, "_mean_freq", None)
        self._median_freq = getattr(orig, "_median_freq", None)
        return self._freq

    def __ridge_filter(self):
        # fallback hook to run original gabor-based ridge_filter if needed
        try:
            from fingerprint_enhancer.fingerprint_image_enhancer import FingerprintImageEnhancer as OrigEnhancer
        except Exception as e:
            raise ImportError("Original enhancer not importable; copy __ridge_filter implementation from original file.") from e
        orig = OrigEnhancer()
        # copy current precomputed fields into orig then call its ridge_filter
        for attr in ("_normim", "_orientim", "_freq", "_mask"):
            if getattr(self, attr, None) is not None:
                setattr(orig, attr, getattr(self, attr))
        orig._FingerprintImageEnhancer__ridge_filter()
        self._binim = getattr(orig, "_binim", None)
        return self._binim