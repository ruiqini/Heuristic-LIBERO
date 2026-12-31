"""Reobserve a target at a second wrist position and validate scale by parallax."""

import cv2, numpy as np
from servo import shift


def shapes(im, kind):
    r, g, b = im.astype("int16").transpose(2, 0, 1)
    if kind == "rim":
        gray = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (5, 5), 1)
        cs = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            1,
            25,
            param1=65,
            param2=23,
            minRadius=13,
            maxRadius=27,
        )
        if cs is not None:
            for u, v, w in cs[0]:
                if (
                    20 < u < 140
                    and 35 < v < 127
                    and 65
                    < gray[int(v) - 10 : int(v) + 10, int(u) - 10 : int(u) + 10].mean()
                    < 175
                ):
                    yield np.array([v, u]), 2 * w, 2 * w, 0.0
        return
    if kind == "spine":
        mask = im.max(2) < 104
    else:
        mask = ((b > r + 14) & (b > g + 7) & (b > 50)) | (
            (r > g + 35) & (r > b + 25) & (g < 134)
        )
    mask[:10] = False
    mask[138:] = False
    mask = cv2.morphologyEx(
        mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), "uint8")
    )
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        (u, v), (w, h), theta = cv2.minAreaRect(c)
        if not (
            6 < min(w, h) < 36 and 13 < max(w, h) < 59 and 14 < u < 147 and 28 < v < 135
        ):
            continue
        if cv2.contourArea(c) < 0.49 * w * h or min(w, h) > 0.81 * max(w, h):
            continue
        yaw = np.deg2rad(-theta if h > w else 90 - theta)
        yield np.array([v, u]), min(w, h), max(w, h), float(yaw)


def observe(b):
    im = b.read(True)
    b.views += 1
    opts = list(shapes(im, b.spec.part))
    if not opts:
        return
    opts.sort(key=lambda x: np.linalg.norm(x[0] - [98, 79]))
    if (
        len(opts) > 1
        and np.linalg.norm(opts[1][0] - [98, 79])
        - np.linalg.norm(opts[0][0] - [98, 79])
        < 12
    ):
        return
    return opts[0]


def acquire(b, k, forced=False):
    if b.stop or b.spec.part == "knob" or b.axis:
        return
    p = b.read("pos")
    a = observe(b)
    if a is None and not forced:
        return
    s = b.plan
    aim = np.array([99, 79])
    if b.spec.part == "rim":
        aim = (
            np.array([76, 79])
            if not b.loop.transfers.standalone
            else np.array([99, 61])
        )
    if not forced:
        if b.t + sum(e[-1] for e in s[k + 1 : -1]) + 12 > b.cap:
            return
        if (
            np.linalg.norm(aim - a[0]) < 12
            and abs(a[3]) < 0.55
            and a[1] < 0.57 * a[2]
            and not b.obstacle
        ):
            return
        if b.spec.part == "rim" and np.linalg.norm(aim - a[0]) < 20:
            return
    # Keep the feature in view while acquiring a baseline.
    delta = aim - a[0] if a is not None else np.subtract(s[k + 4][:2], p[:2])
    if np.linalg.norm(delta) < 5:
        delta = np.array([-1.0, 0.0])
    target = p[:2] + delta / np.linalg.norm(delta) * (44 if a is not None else 104)
    b.drive((*target, p[2], -1, 13), 13)
    if b.stop:
        return
    q = b.read("pos")
    z = observe(b)
    b.events.append(["look", k, int(a is not None), int(z is not None)])
    if z is None:
        return
    scale = 2.9
    if a is not None:
        pix = z[0] - a[0]
        move = q[:2] - p[:2]
        scale = float(move @ pix / max(1, pix @ pix))
        if (
            not 1.65 < scale < 5.3
            or np.linalg.norm(pix * scale - move) > 13
            or abs(z[2] - a[2]) > 7
        ):
            return
    elif not forced:
        return
    loc = q[:2] + (aim - z[0]) * scale
    if b.spec.part == "rim" and not b.loop.transfers.standalone:
        loc += [38, -5]
    if np.linalg.norm(loc - s[k + 1][:2]) > 180:
        return
    b.events.append(
        [
            "measure",
            k,
            round(scale, 2),
            round(z[1] * scale),
            round(z[2] * scale),
            round(z[3], 2),
        ]
    )
    return loc, z[1] * scale, z[2] * scale, z[3]
