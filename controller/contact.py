"""Optional contact before grasp or placement, triggered by visible obstructions."""

import cv2, numpy as np
from vision import walls, anchors
from servo import shift


def lid(b, k):
    if b.width() < 0.025 or b.cap - b.t < 119 or b.spec.receiver != "basket":
        return False
    anchor = next((x for x in anchors(b.i) if x[0] == k), None)
    if anchor is None:
        return False
    _, u, v, r, *_ = anchor

    def white(im):
        crop = im[v - r : v + r, u - 31 : u + 32, :3]
        return ((np.ptp(crop, axis=2) < 12) & (crop.min(2) > 130)).sum()

    if white(b.image()) - white(b.first) < 240:
        return False
    b.events.append("lid_sweep")
    x, y, z = b.plan[k + 1][:3]
    x -= 13 if b.spec.radius > 40 else 0
    d = b.spec.margin
    for dy, dz, g, n in [
        (-155, 87, 1, 39),
        (-155, 3, 1, 14),
        (d - 1, 3, 1, 30),
        (d + 9, 87, 1, 14),
        (-3, 78, 1, 18),
        (-3, -1, 1, 12),
        (-3, 4, -1, 11),
        (-3, 87, -1, 12),
    ]:
        if b.stop:
            break
        b.drive((x, y + dy, z + dz, g, n), n)
        # After clearing the basket rim, recenter the carried load before release.
        if dy == -3 and dz == 78:
            x += 70
    return True


def package(im):
    r, g, b = im.astype("int16").transpose(2, 0, 1)
    m = ((b > r + 14) & (b > g + 8) & (b > 50)).astype("uint8")
    data = [
        (x + w / 2, y + h / 2)
        for x, y, w, h, n in cv2.connectedComponentsWithStats(
            cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), "uint8"))
        )[2][1:]
        if 85 < y < 215 and 90 < n < 360 and 8 < w < 23 and 13 < h < 30
    ]
    if len(data) == 1:
        return data[0]


def stage(b, k):
    if b.spec.part != "carton" or not b.obstacle or b.cap - b.t < 237:
        return
    w = walls(b.first)
    uv = package(b.first)
    if not w or uv is None:
        return
    u, v = uv
    left, top, width, height, _ = w[0]
    if height > width * 2 or not (
        left + width - 4 < u < left + width + 30
        and top < v + 6
        and top + height > v - 14
    ):
        return
    # Plane calibration for this workstation. Slide parallel to the partition and reobserve.
    if b.spec.receiver != "bowl":
        return
    x = round(-60 + 4.6 * (v - 157.5))
    y = round(118 + 3.25 * (u - 165.5 - 0.20 * (v - 157.5)))
    z = b.plan[k][2]
    for dx, dz, n in [(-104, 269, 16), (-104, 1, 34), (122, 1, 33), (134, 205, 23)]:
        b.drive((x + dx, y + 24, z + dz, 1, n), n)
        if b.stop:
            return
    a = package(b.image())
    dx, dy = (
        (148, 0)
        if a is None
        else (round(4.6 * (a[1] - v)), round(3.25 * (a[0] - u - 0.20 * (a[1] - v))))
    )
    if dx < 55:
        dx = 148
    b.events.append(["slide", dx, dy])
    for j in range(k, k + 3):
        q = b.plan[j]
        b.plan[j] = (x + dx, y + dy, *q[2:])
    b.drive((x + dx, y + dy, z + 163, -1, 13), 13)
    for j, n in enumerate([25, 12, 38, 36, 24, 11, 6], k):
        q = b.plan[j]
        b.plan[j] = (*q[:-1], n)
    b.axis = True
