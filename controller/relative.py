import cv2, numpy as np
from servo import shift
import skills


def match(img, ref, r):
    z = cv2.matchTemplate(
        img, ref[19 - r : 19 + r, 19 - r : 19 + r], cv2.TM_CCOEFF_NORMED
    )
    _, score, _, (u, v) = cv2.minMaxLoc(z)
    return score, np.array([u + r - 25, v + r - 25])


def align(b):
    if len(b.loop.starts) < 2 or b.i not in skills.T:
        return
    from agent import bank

    for h, t in zip(b.loop.starts, skills.T[b.i][-2::-1]):
        x, y, W, _ = t
        a = bank[str((b.i, x, y))]
        im = b.im[y - 25 : y + 25, x - 25 : x + 25]
        score, d = match(im, a, 12)
        if score < 0.8 or b.reg.weak:
            if b.reg.weak and b.reg.matrix is not None:
                continue
            # Verify shape at a second scale when the appearance match is weak.
            e, q = match(cv2.Canny(im, 25, 80), cv2.Canny(a, 25, 80), 9)
            if e < 0.51 or score < 0.55 or np.linalg.norm(d - q) > 1.5:
                continue
        if not 1.5 < np.linalg.norm(d) < 13:
            continue
        dx, dy = np.rint(d @ np.array(W)[:2]).astype(int)
        if h == b.loop.starts[0]:
            b.lead_shift = np.hypot(dx, dy)
        ox, oy = skills.locate(
            np.pad(a, ((y - 19, 256 - y - 19), (x - 19, 256 - x - 19))), t
        )
        p = b.plan[h]
        shift(b.plan, h, h + 4, ox + dx - p[0], oy + dy - p[1])
