"""All planar coordinates are mm in the estimated receiver frame."""

import numpy as np
from servo import shift


def footprint(grip, fallen, r):
    # Contact and far end of the settled body, including the release drift.
    if fallen:
        return grip + r * np.array([[0.32, 0.22], [1.58, 0.58]])
    return np.array([grip, grip])


def solve(pref, segment, r, half, slack):
    # Distance to a swept capsule plus distance to each of four boundaries.
    a, z = segment
    axis = z - a
    nodes = np.linspace(-half, half, 21)
    q = np.vstack([pref, np.stack(np.meshgrid(nodes, nodes), -1).reshape(-1, 2)])
    edge = half - np.max(abs(q), 1)
    t = np.clip((q - a) @ axis / max(1, axis @ axis), 0, 1)
    sep = np.linalg.norm(q - a - t[:, None] * axis, axis=1) - 2 * r
    score = (
        np.minimum(edge, slack)
        + np.minimum(sep, slack)
        - 0.24 * np.linalg.norm(q - pref, axis=1)
    )
    return q[np.argmax(score)], edge[0], sep[0]


def refine(b, k, phase):
    recover(b, k, phase)
    register(b, k)
    if not b.spec.shared or b.stop or hasattr(b, "factor"):
        return
    if phase == "release" and k == b.anchor + 6:
        b.contact_xy = b.read("pos")[:2].copy()
    if (
        phase != "transport"
        or k <= b.anchor + 4
        or not hasattr(b, "contact_xy")
        or b.width() < 0.003
    ):
        return
    r = b.spec.radius
    half = b.spec.margin - round(0.28 * r)
    center = b.center + [-4, 0]
    grip = b.contact_xy - center
    if np.max(abs(grip)) > half + r:
        return
    s = b.plan
    drift = np.array([-3, 15]) if b.width() > 0.03 else np.zeros(2)
    pref = s[k][:2] - center + drift
    seg = footprint(
        grip, getattr(b, "busy", 0) > 0 and getattr(b, "last_width", 0) > 1.5 * r, r
    )
    return


def register(b, k):
    if b.stop or not b.spec.shared or k != b.anchor + 4 or hasattr(b, "factor"):
        return
    r, g, c = b.first.astype("int16").transpose(2, 0, 1)
    v, u = np.where(((r - np.maximum(g, c) > 50) & (r > 90))[:190, :123])
    if len(u) < 160:
        return
    w, h = np.ptp(u) + 1, np.ptp(v) + 1
    if not (30 <= w <= 44 and 0.5 * w < h < 0.83 * w):
        return
    b.wide = w >= 38
    x, y = (u.min() + u.max()) * 0.5, (v.min() + v.max()) * 0.5
    dz = getattr(b, "elevation", 0)
    # Backproject the support marker at its estimated height.
    dy = y - 154 + dz / 4
    center = np.array([-58 + 4.25 * dy, -200 + 3 * (x - 63) + 0.85 * dy])
    if w > 38:
        center[0] += round((w - 34) * 2.5)
    correction = np.rint(center - b.center + [4, 0]).astype(int)
    if max(abs(correction)) < 15 or max(abs(correction)) > 140:
        return
    b.reframed = True
    b.center += correction
    for j in b.loop.starts:
        shift(b.plan, j + 4, j + 8, *map(int, correction))
    b.events.append(["frame", *map(int, correction)])


def recover(b, k, phase):
    if (
        b.stop
        or not b.spec.shared
        or phase != "transport"
        or k != b.anchor + 4
        or b.width() > 0.0035
        or b.retries
        or b.lag
    ):
        return
    import cv2
    from recovery import compress

    im = b.image()
    p = b.read("pos")
    s = b.plan
    peaks = []
    for x, y, w, h, n in cv2.connectedComponentsWithStats(
        (im.max(2) < 65).astype("uint8")
    )[2][1:]:
        u = x + w // 2
        v = y + h // 2
        if not (
            8 < n < 52
            and 3 <= w <= 9
            and 3 <= h <= 10
            and 90 < u < 240
            and 90 < v < 200
        ):
            continue
        if (im[v - 6 : v + 7, u - 10 : u + 11].min(2) > 145).mean() < 0.27:
            continue
        q = np.rint(
            [38 + 4 * (v - 148), 58 + 2.72 * (u - 149) - 0.25 * (v - 148)]
        ).astype(int)
        if np.linalg.norm(p[:2] - q) < 3.2 * b.spec.radius:
            peaks.append(q)
    if len(peaks) != 1 or b.cap - b.t < 255:
        return
    goal = peaks[0]
    z = min(s[k - 3][2], s[k - 4][2] - 162)
    b.retries += 1
    for level, g, ticks in [
        (z + 122, -1, 8),
        (z, -1, 17),
        (z, 1, 11),
        (z + 152, 1, 18),
    ]:
        b.drive((*goal, level, g, *s[k - 4][4:]), ticks)
        if b.stop:
            return
    b.events.append(["capture", *map(int, goal), round(b.width() * 1000)])
    s[k:] = compress(s[k:], b.cap - b.t + 21)


def avoid(b, k, phase):
    if (
        not b.spec.shared
        or b.stop
        or b.width() < 0.004
        or phase != "lower"
        or k != b.anchor + 5
    ):
        return
    import cv2

    def mask(im):
        r, g, c = im.astype("int16").transpose(2, 0, 1)
        return ((r > 105) & (r - np.maximum(g, c) > 80)).astype("uint8")

    prev = mask(b.first)
    now = mask(b.image())
    v, u = np.where(prev[100:190, :115])
    if len(v) < 90:
        return
    s = b.plan
    center = b.center + [-4, 0]
    r = b.spec.radius
    for x, y, w, h, n in cv2.connectedComponentsWithStats(now)[2][1:]:
        if (
            n < 220
            or h < 25
            or y < 85
            or x >= 110
            or prev[y : y + h, x : x + w].sum() > 0.5 * n
        ):
            continue
        top = x + np.where(now[y : y + 9, x : x + w])[1].mean()
        pole = np.array(
            [4.5 * (y + 35 - 100 - np.median(v)), 3 * (top - np.median(u) + 5)]
        )
        if np.linalg.norm(pole) > 1.7 * r:
            continue
        # The corridor cannot hold two bodies and the post. Sweep towards
        # the far free edge at the current lift, then return above the slot.
        if b.cap - b.t < 196:
            return
        a = s[k]
        p = b.read("pos")
        height = a[2] + round(1.8 * r)
        target = center + [pole[0], round(3 * r)]
        n = int(np.clip(round((target[1] - p[1]) / 10), 8, 19))
        blocked = p[2] > a[2] + 50 and abs(pole[0]) < 0.65 * r
        if blocked:
            b.drive((p[0], p[1] - round(1.4 * r), height + 15, *a[3:]), 7)
        b.drive((*map(round, target), height, *a[3:]), n + 5 * blocked)
        if (
            b.read("pos")[1] - center[1] > 1.8 * r
            and b.width() < 0.02
            and abs(pole[0]) < 0.8 * r
        ):
            shift(s, k, k + 3, 0, round(0.6 * r))
        b.drive((*s[k][:2], height, *a[3:]), n)
        for j, limit in [(k + 1, 7), (k + 2, 10), (k + 6, 16)]:
            q = s[j]
            s[j] = (*q[:-1], min(limit, q[-1]))
        b.events.append(["sweep", *map(round, pole)])
        return
