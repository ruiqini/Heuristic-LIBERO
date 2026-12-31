"""Metric, planar approximation. All candidates are evaluated in millimetres."""

import numpy as np, cv2
from servo import shift
from vision import walls


def grasp(b, k, measurement, blocked=False):
    if measurement is None:
        return
    xy, width, length, yaw = measurement
    if b.spec.part == "rim":
        return
    # width estimate has high variance under image blur. Test orientations, finger
    # sweep and projected wall clearance before changing the nominal approach.
    s = b.plan
    if b.spec.part == "spine" and width > 60 and length / width < 2.15:
        # The detected face is much broader than the spine. Use the table plane.
        for j in (k + 1, k + 2):
            a = s[j]
            s[j] = (*a[:2], 903, *a[3:])
    r, g, blue = b.read(True).astype("int16").transpose(2, 0, 1)
    b.views += 1
    wall = (blue > r + 13) & (blue > g + 4) & (g > r + 5) & (blue < 140)
    boxes = cv2.connectedComponentsWithStats(wall.astype("uint8"))[2][1:]
    masks = [(x, y, w, h) for x, y, w, h, n in boxes if n > 125 and max(w, h) > 38]
    points = []
    for u, v, w, h in masks:
        for x in np.linspace(u, u + w, 7):
            for y in np.linspace(v, v + h, 7):
                points.append(b.read("pos")[:2] + np.array([99 - y, 79 - x]) * 2.65)
    if not blocked and not points and abs(yaw) < 0.28 and width < 60:
        return
    opts = []
    for psi in (yaw, 0.0, yaw - 0.18, yaw + 0.18):
        axis = np.array([np.cos(psi), np.sin(psi)])
        normal = np.array([-axis[1], axis[0]])
        span = width * abs(np.cos(psi - yaw)) + length * abs(np.sin(psi - yaw))
        if span > 82:
            continue
        for f in (0, -0.2, 0.2, -0.32, 0.32):
            pt = xy + f * length * axis
            for tilt in [0, -0.48, 0.48] if points or blocked else [0]:
                clearance = 100
                if points:
                    fingers = np.array([pt + normal * j for j in (-45, 45)])
                    palm = pt + normal * 125 * np.sin(tilt)
                    clear = np.linalg.norm(fingers[:, None] - points, axis=2).min() - 11
                    clearance = min(
                        clear, np.linalg.norm(palm - points, axis=1).min() - 48
                    )
                score = (
                    abs(f) * 20
                    + abs(tilt) * 6
                    + abs(psi) * 3
                    + span * 0.22
                    + max(0, 12 - clearance) * 4
                )
                opts.append((score, pt, tilt, psi, clearance))
    if not opts:
        b.events.append(["span_limit", round(width), round(length)])
        return
    _, pt, tilt, psi, clear = min(opts, key=lambda t: t[0])
    b.events.append(
        ["geometry", len(opts), round(psi, 2), round(tilt, 2), round(clear)]
    )
    for j in range(k + 1, k + 4):
        a = s[j]
        s[j] = (*pt, a[2], a[3], tilt, psi, a[-1])
    b.axis = True


def free_slot(b, k):
    if b.stop or b.width() < 0.003 or b.spec.shared:
        return
    # Camera-plane anchor, local Jacobian, and room for the footprint.
    key = b.spec.receiver
    cal = {
        "basket": (205, 137, 6.4, 3.6),
        "plate": (195, 186, 3.75, 2.75),
        "drawer": (65, 124, 4.0, 3.0),
        "slot": (88, 107, 3.8, 2.7),
        "disk": (66, 151, 4.3, 3.0),
        "bowl": (130, 143, 4.0, 3.1),
    }
    u, v, g, l = cal[key]
    im = b.image()
    r, green, blue = im.astype("int16").transpose(2, 0, 1)
    change = np.max(np.abs(im.astype("int16") - b.first), axis=2) > 50
    mask = change & (
        (r > green + 20) & (green < 75)
        | ((im.min(2) > 127) & (np.ptp(im, axis=2) < 20))
    )
    yy, xx = np.where(mask)
    d = np.array([(yy - v) * g, (xx - u) * l]).T
    d = d[np.linalg.norm(d, axis=1) < b.spec.margin]
    if len(d) < 110:
        return
    room = b.spec.margin - b.spec.radius
    candidates = [
        np.array([i, j])
        for i in range(-room, room + 1, 6)
        for j in range(-room, room + 1, 6)
        if i * i + j * j <= room * room
    ]

    def cost(t):
        return (
            np.linalg.norm(d - t, axis=1) < b.spec.radius
        ).sum() + 0.7 * np.linalg.norm(t)

    winner = min(candidates, key=cost)
    if cost(winner) + 40 >= cost(np.zeros(2)):
        b.events.append(["full", len(d)])
        return
    shift(b.plan, k, k + 4, *map(int, winner))
    b.events.append(["slot", *map(int, winner)])
