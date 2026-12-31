"""Estimate a shared support frame before assigning slots."""

import cv2, numpy as np
from servo import raise_by, shift


def fit(b):
    if not b.spec.shared:
        return
    s = b.plan
    starts = b.loop.starts
    r, g, c = b.raw_scene.astype(np.int16).transpose(2, 0, 1)
    rings = [
        (w, h, x + w / 2, y + h / 2)
        for x, y, w, h, n in cv2.connectedComponentsWithStats(
            ((r > 90) & (r - np.maximum(g, c) > 50)).astype("uint8")
        )[2][1:]
        if n > 65 and x < 120 and 0.5 < h / w < 0.85
    ]
    if not rings:
        return
    w, h, u, v = max(rings)
    b.ring_visible = True
    # A vertical displacement with preserved apparent diameter is height,
    # not a translation along the work surface.
    d = b.moved.get(starts[0] + 4)
    if d and d[0] < -60 and 31 <= w <= 41 and v < 143:
        z = round((155 - v) * 4 / 10) * 10
        for a in starts:
            shift(s, a + 4, a + 8, -d[0], -d[1])
            raise_by(s, [a + 4, a + 5, a + 6], z)
        raise_by(s, range(starts[0]), z)
        b.elevation = z
        b.events.append(["elevation", z])
    elif abs(v - 155) < 14 and 21 < w < 30 and abs(u - 66) < 22:
        b.factor = round(w / 34, 1)
        b.events.append(["scale", b.factor])
        # Smaller active disk: approach the top instead of the shoulder.
        raise_by(s, [starts[0] + 1, starts[0] + 2], 48)
        for a in starts:
            if a == starts[0]:
                continue
            caps = []
            im = b.raw_scene
            for x, y, ww, hh, n in cv2.connectedComponentsWithStats(
                (im.max(2) < 65).astype("uint8")
            )[2][1:]:
                if not (8 < n < 50 and 3 <= ww <= 9 and 3 <= hh <= 10):
                    continue
                i, j = x + ww // 2, y + hh // 2
                if (
                    184 < i < 244
                    and 100 < j < 149
                    and (im[j - 6 : j + 7, i - 10 : i + 11].min(2) > 145).mean() > 0.27
                ):
                    caps.append((i, j))
            if len(caps) == 1:
                i, j = caps[0]
                xy = np.rint(
                    [-41 + 4.25 * (j - 120), 230 + 2.97 * (i - 210) - 0.98 * (j - 120)]
                )
                shift(s, a, a + 4, *map(int, xy - s[a][:2]))
                raise_by(s, [a + 1, a + 2], 13)


def layout(b, k, phase):
    if not hasattr(b, "factor"):
        return False
    if phase == "transport":
        s = b.plan
        center = b.center + [-4 + round(150 * b.factor) - 150, 0]
        radius = b.spec.margin - 11
        side = round(radius * b.factor / np.sqrt(2))
        jaw = 48 if 0.03 < b.width() < 0.07 else 16
        goal = center + (
            [-side + 20, -side] if k == b.anchor + 4 else [side, side - jaw]
        )
        shift(s, k, k + 4, *map(round, goal - s[k][:2]))
        return True
    return False


def alternate(b, k, phase):
    if (
        phase != "approach"
        or k <= b.anchor
        or not b.spec.shared
        or b.reg.weak
        or hasattr(b, "factor")
    ):
        return
    im = b.first.astype(np.int16)
    a = b.plan[k]
    r, g, c = im.transpose(2, 0, 1)
    metal = (im.min(2) > 145) | (
        (r > 98) & (g > 61) & (c < 65) & (g - c > 44) & (r - g < 100)
    )
    _, _, boxes, ct = cv2.connectedComponentsWithStats((im.max(2) < 70).astype("uint8"))
    peaks = []
    for (x, y, w, h, n), (u, v) in zip(boxes[1:], ct[1:]):
        if (
            7 <= n <= 56
            and w <= 9
            and h <= 11
            and 190 < u < 246
            and 110 < v < 151
            and metal[y - 4 : y + h + 5, x - 6 : x + w + 6].mean() > 0.23
        ):
            peaks.append((u, v))
    if not peaks:
        return
    u, v = min(peaks, key=lambda p: p[1])
    target = np.rint([-55 + 4.5 * (v - 127), 250 + 3 * (u - 213) - (v - 131)])
    err = target - a[:2]
    # Prefer the top feature if the appearance template identifies the same
    # instance twice, has lost contrast or has moved beyond its search window.
    overlap = (
        np.linalg.norm(np.subtract(a[:2], b.plan[b.anchor][:2])) < 3.2 * b.spec.radius
    )
    color = (g - c > 44) & metal
    if not (overlap or color[115:170, 185:245].sum() > 180 or u >= 228):
        return
    if np.linalg.norm(err) < 0.9 * b.spec.radius:
        return
    shift(b.plan, k, k + 4, *map(int, err))
    b.events.append(["reassociate", *map(int, err)])


def clear_slot(b, k, phase):
    if (
        not getattr(b, "elevation", 0)
        or phase != "transport"
        or k == b.anchor + 4
        or b.stop
    ):
        return
    s = b.plan
    # Project a change mask around the elevated receiver and test whether
    # the newly added silhouette extends across the middle of the platform.
    im = b.image().astype("int16")
    added = (
        (im.min(2) > 148) & (np.ptp(im, 2) < 32) & (np.max(abs(im - b.first), 2) > 32)
    )
    y, x = np.nonzero(added[72:146, 20:99])
    if len(y) < 130:
        return
    top = np.percentile(y, 12) + 72
    if top <= 155 - b.elevation / 4 - 31:
        return
    # The open aisle is the negative lateral half. Reserve vertical clearance.
    # Plan a contact point on the free boundary of the support.
    radius = b.spec.margin - 0.2 * b.spec.radius
    lateral = b.spec.radius + 6
    edge = np.sqrt(max(0, radius**2 - lateral**2))
    goal = b.center + [round(edge) - 4, -lateral - 15]
    shift(s, k, k + 4, *map(round, goal - s[k][:2]))
    raise_by(s, [k], round(0.7 * b.elevation))
    b.events.append(["open_aisle", round(top)])


def contact(b, k, phase):
    if not b.spec.shared or b.stop:
        return
    s = b.plan
    if b.lag >= 10 and getattr(b, "ring_visible", False):
        if 0 < k < b.anchor - 1:
            return True
        if k == b.anchor and not hasattr(b, "factor"):
            raise_by(s, [k + 1, k + 2], 48)
            raise_by(s, [k + 5, k + 6], 33)
            b.events.append("delay_margin")
    return False
