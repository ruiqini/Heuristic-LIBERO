import numpy as np


def silhouette(first, now):
    im = now.astype("int16")
    r, g, b = first.astype("int16").transpose(2, 0, 1)
    v, u = np.where((r - np.maximum(g, b) > 50) & (r > 90))
    if len(v) < 100:
        return
    x, y = np.median(u), np.median(v)
    change = np.max(abs(im - first), 2) > 35
    fg = change & (np.ptp(im, 2) < 32) & (im.min(2) > 158)
    v, u = np.where(fg)
    idx = (abs(u - x) < 45) & (v > y - 69) & (v < y + 27)
    if idx.sum() < 85:
        return
    return (np.median(v[idx]) - y, np.percentile(v[idx], 10) - y, np.median(u[idx]) - x)


def corridor(b, k, phase):
    if not b.spec.shared or b.stop or k <= b.anchor + 7:
        return
    s = b.plan
    if phase == "lift":
        from vision import walls

        # A narrow upright partition lies across the transport lane.
        ridges = [
            h
            for x, y, w, h, n in walls(b.image())
            if 90 < x < 195 and h > 3 * w and h > 24
        ]
        if not ridges:
            return
        # Carry the base above the estimated top before lateral travel.
        top = s[k][2] + round(np.clip(max(ridges) * 4.5, 125, 200))
        for j in (k, k + 1):
            a = s[j]
            s[j] = (*a[:2], max(a[2], top), *a[3:])
        b.wall_top = top
        b.events.append(["crossing", top])
    if phase == "transport" and hasattr(b, "wall_top") and b.width() > 0.003:
        for _ in range(8):
            if b.stop or b.read("pos")[2] > b.wall_top - 24:
                break
            b.drive(s[k - 1], 1)
        a = s[k + 1]
        s[k + 1] = (*a[:-1], a[-1] + 8)
