"""Native adjacent-frame registration and square-640 preprocessing for NPS."""
import math

import cv2
import numpy as np


class Motion:
    def __init__(self, mode):
        if mode not in ('lk', 'sift'):
            raise ValueError(mode)
        self.mode = mode
        self.previous = None
        self.feature = None
        self.frames = 0
        self.sift = cv2.SIFT_create(nfeatures=2000) if mode == 'sift' else None

    def _sift(self, gray):
        points, descriptors = self.sift.detectAndCompute(gray, None)
        previous = self.feature
        self.feature = (points, descriptors)
        if self.frames < 5 or previous[1] is None or descriptors is None:
            return None
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(previous[1], descriptors, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .75*p[1].distance]
        if len(good) < 4:
            return None
        before = np.float32([previous[0][m.queryIdx].pt for m in good])
        after = np.float32([points[m.trainIdx].pt for m in good])
        cv2.setRNGSeed(0)
        matrix, mask = cv2.findHomography(before, after, cv2.RANSAC, 3.)
        if matrix is None or mask is None or mask.sum() < 4 or abs(matrix[2, 2]) < 1e-12:
            return None
        matrix = matrix / matrix[2, 2]
        return matrix if np.isfinite(matrix).all() and abs(np.linalg.det(matrix)) >= 1e-10 else None

    def _lk(self, gray):
        h, w = gray.shape
        work = cv2.resize(gray, (w//2, h//2))
        corners = cv2.goodFeaturesToTrack(work, maxCorners=1000, qualityLevel=.01,
                                          minDistance=1, blockSize=3)
        previous = self.feature
        self.feature = (work, corners)
        if previous is None:
            return None
        matrix = np.eye(3)
        if previous[1] is not None:
            forward, ok, _ = cv2.calcOpticalFlowPyrLK(previous[0], work, previous[1], None)
            used = ok.ravel().astype(bool)
            if used.sum() > 4:
                affine, _ = cv2.estimateAffinePartial2D(previous[1][used], forward[used], method=cv2.RANSAC)
                if affine is not None:
                    matrix[:2] = affine
                    matrix[:2, 2] *= 2.
        return matrix

    def step(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.previous is not None and gray.shape != self.previous.shape:
            raise ValueError('Frame resolution changed inside the clip')
        matrix = self._lk(gray) if self.mode == 'lk' else self._sift(gray)
        h, w = gray.shape
        if matrix is None:
            residual = np.zeros_like(gray)
        else:
            warped = cv2.warpPerspective(self.previous, matrix, (w, h), flags=cv2.INTER_LINEAR)
            valid = cv2.warpPerspective(np.ones_like(gray), matrix, (w, h), flags=cv2.INTER_NEAREST)
            residual = cv2.absdiff(gray, warped) * valid
        self.previous = gray
        self.frames += 1
        return residual


def rgb_canvas(bgr):
    h, w = bgr.shape[:2]
    scale = 640 / max(h, w)
    rh, rw = min(640, math.ceil(h*scale)), min(640, math.ceil(w*scale))
    top, left = (640-rh)//2, (640-rw)//2
    packed = np.full((640, 640, 3), 114, np.uint8)
    packed[top:top+rh, left:left+rw] = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
    geo = dict(native_width=w, native_height=h, resized_width=rw, resized_height=rh,
               scale_x=rw/w, scale_y=rh/h, left=left, top=top)
    return np.ascontiguousarray(packed.transpose(2, 0, 1)[None], dtype=np.float32)/255., geo


def residual_canvas(raw, geo):
    if raw.dtype != np.uint8 or raw.shape != (geo['native_height'], geo['native_width']):
        raise ValueError('Expected one native-resolution uint8 residual plane')
    rh, rw = geo['resized_height'], geo['resized_width']
    top, left = geo['top'], geo['left']
    packed = np.zeros((640, 640), np.uint8)
    smooth = cv2.GaussianBlur(raw, (5, 5), sigmaX=1.5, sigmaY=1.5)
    packed[top:top+rh, left:left+rw] = cv2.resize(smooth, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return packed.astype(np.float32)/255.
