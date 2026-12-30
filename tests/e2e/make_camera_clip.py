"""Make the fake camera picture for the browser test: a real photo of a cup, slow hand-like
motion, and a gray card that slides over the cup and away again. Not a benchmark."""
import subprocess
import sys

import cv2
import numpy as np
from skimage import data

out, portrait = sys.argv[1], len(sys.argv) > 2
W, H = (720, 1280) if portrait else (1280, 720)
img = cv2.cvtColor(data.coffee(), cv2.COLOR_RGB2BGR)  # 600x400, public domain (scikit-image)
FPS, N = 15, 15 * 16
ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                       "-i", "-", "-c:v", "mjpeg", "-q:v", "4", "-pix_fmt", "yuvj420p", out], stdin=subprocess.PIPE)
for i in range(N):
    a = 2 * np.pi * i / N
    k = 1.7 if portrait else 1.8
    cx, cy = 300 + 12 * np.sin(2 * a), 200 + 6 * np.sin(3 * a)
    M = np.float32([[k, 0, W / 2 - k * cx], [0, k, H / 2 - k * cy]])
    f = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    t = i / FPS
    if 6 <= t < 11:  # slides in for 1 s, covers for 3 s, slides out for 1 s
        s = min((t - 6), 1, 11 - t)
        w = int(W * (0.95 if portrait else 0.8))
        x = int(-w + s * (w + (W - w) / 2))
        f[int(H * .02):int(H * .98), max(x, 0):max(x + w, 0)] = (96, 100, 104)
    ff.stdin.write(f.tobytes())
ff.stdin.close()
raise SystemExit(ff.wait())
