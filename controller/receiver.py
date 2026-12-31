import numpy as np
from vision import anchors, project
from skills import drift


def track(b, k, d):
    if k not in (4, 5) or 4 in b.moved or b.width() < 0.002:
        return d
    if (k == 5) != (b.spec.receiver == "basket"):
        return d
    for h, x, y, r, g, l in anchors(b.i):
        if h != 4:
            continue
        if r < 18:
            continue
        # Vote for coherent displacement of the center and an outside corner.
        offsets = [
            drift(b.first, b.image(), x + u, y + v, 9) for u, v in [(0, 0), (9, -8)]
        ]
        a, u, v = offsets[0]
        s, m, n = offsets[1]
        if min(a, s) < 0.42 or np.hypot(m - u, n - v) > 12 or np.hypot(m, n) < 12:
            return d
        dx, dy = project(x, g, l, m, n)
        gain = 1.36
        return round(dx * gain), round(dy * gain)
    return d
