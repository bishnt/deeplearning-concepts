"""An original 16 x 16 colour cat, and the facts computed from it (numpy only). Run: python 19_mlp_images/cat.py"""
import numpy as np

ART = ["................",
       "..o.....o.......",
       "..oo...oo.......",
       "..ooooooo.......",
       "..ogoooqo....oo.",
       "..oooopoo.....o.",
       "..ooowwwo.....o.",
       "...ooooo......o.",
       "....ooooooooooo.",
       "....oooooooooo..",
       "....ooowwoooooo.",
       "....oooooooooo..",
       "....oo.oo..oo...",
       "GGGGwwGwwGGwwGGG",
       "GGGGGGGGGGGGGGGG",
       "GGGGGGGGGGGGGGGG"]
COL = {".": (45, 70, 120), "o": (235, 145, 55), "g": (60, 200, 110), "q": (60, 200, 110), "p": (235, 95, 130),
       "w": (240, 235, 225), "G": (65, 125, 70)}
CAT = np.array([[COL[ch] for ch in row] for row in ART], np.uint8)


def shifted(k):
    """the same scene with the camera panned: everything moves k pixels right, the left edge is repeated."""
    out = CAT.copy()
    out[:, k:] = CAT[:, :16 - k]
    out[:, :k] = CAT[:, :1]
    return out


def edges(img):
    """response of one 3 x 3 vertical-edge filter on the grey image (14 x 14, absolute value, 0..1)."""
    g = img.astype(float).mean(2)
    k = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
    r = np.array([[abs((g[i:i + 3, j:j + 3] * k).sum()) for j in range(14)] for i in range(14)])
    return r / 600.0


CHANGED = float((shifted(3) != CAT).mean())
CONV_PARAMS = 64 * (3 * 3 * 3) + 64
DENSE_PARAMS = 224 * 224 * 3 * 1000 + 1000

if __name__ == "__main__":
    print("values changed by a 3 px shift:", round(100 * CHANGED, 1), "%")
    print("dense", DENSE_PARAMS, "conv", CONV_PARAMS)
