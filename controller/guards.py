"""Feedback during descent and transport, derived from shared transfer phases."""

import numpy as np, cv2
from servo import shift
from vision import anchors


def align(b, k):
    s = b.plan
    block = b.loop.transfers.by_step[k]
    a = s[k]
    if b.retries or b.lag:
        return
    diff = b.read("pos") - a[:3]
    if b.cap - b.t > 140 and (
        35 < np.linalg.norm(diff) < 160 or b.spec.part == "spine"
    ):
        for _ in range(12):
            if b.stop or np.linalg.norm(b.read("pos") - a[:3]) < 12:
                break
            b.drive(s[k - 1], 1)


def marker(im):
    r, g, h = im.astype("int16").transpose(2, 0, 1)
    v, u = np.where((r - np.maximum(g, h) > 50) & (r > 90))
    if len(u) > 150:
        return np.median(u), np.median(v), len(u)


def follow_support(b, k):
    if b.stop:
        return
    for h, x, y, r, g, l in anchors(b.i):
        if h != k - 1:
            continue
        p = marker(b.first)
        if p is None or np.hypot(x - p[0], y - p[1]) > 13:
            return
        q = marker(b.image())
        if q is None or q[2] < 0.55 * p[2]:
            return
        u, v = np.subtract(q[:2], p[:2])
        if not 23 < np.hypot(u, v) < 55:
            return
        dx = round(v * g * 0.7)
        dy = round((u - (x - 128) * 0.0048 * v) * l)
        s = b.plan
        if b.spec.shared and hasattr(b, "center"):
            # A translated receiver requires a new occupied ROI and a new motion budget.
            b.displacement = np.array([u, v])
            dx, dy = round(v * g * 0.95), round((u - (x - 128) * 0.0048 * v) * l * 1.2)
            b.center += [dx, dy]
            from recovery import compress

            s[k + 1 :] = compress(s[k + 1 :], b.cap - b.t - 21 - (s[k][-1] - 10))
        shift(s, k, k + 3, dx, dy)
        for j in b.loop.starts:
            if j > k:
                shift(s, j + 4, j + 8, dx, dy)
        b.events.append(["support", dx, dy])
        b.drive((*s[k][:2], *s[k - 1][2:]), 16)
        b.drive(s[k], 5)


def rim(im):
    m = (np.ptp(im, axis=2) < 20) & (im[:, :, 0] > 65) & (im[:, :, 0] < 165)
    m[:95] = False
    m[167:] = False
    m[:, :115] = False
    m[:, 178:] = False
    parts = cv2.connectedComponentsWithStats(m.astype("uint8"))[2][1:]
    fits = [
        (x + min(16, w / 2), y + h / 2)
        for x, y, w, h, n in parts
        if 220 < n < 740 and 22 < w < 46 and 15 < h < 34
    ]
    if len(fits) == 1:
        return np.array(fits[0])


def salvage(b, k):
    if b.stop or b.width() > 0.0028 or b.retries or b.obstacle or b.lag:
        return False
    if b.spec.part != "rim" or b.loop.transfers.standalone or b.cap - b.t < 77:
        return False
    a = rim(b.first)
    q = rim(b.image())
    if a is None or q is None:
        return False
    u, v = q - a
    dx, dy = round(5 * v), round(2.7 * u)
    b.retries += 1
    s = b.plan
    b.events.append(["recenter", dx, dy])
    shift(s, k - 2, k + 1, dx, dy)
    for j in [k, k + 1]:
        t = s[j]
        s[j] = (*t[:2], t[2] - 18, *t[3:])
    for j, n in zip(range(k - 2, k + 4), (25, 11, 21, 16, 4, 6)):
        if b.stop:
            break
        b.drive(s[j], n)
    return True


def fixture(b, k, phase):
    s = b.plan
    if k + 1 in b.loop.starts:
        b.fixture = b.read("pos")[:2].copy()
    if phase is None or b.stop:
        return
    h = b.loop.transfers.by_step[k].start
    if phase == "descend":
        if (
            hasattr(b, "fixture")
            and b.spec.part == "rim"
            and not b.obstacle
            and not b.lag
        ):
            dx, dy = b.fixture - s[k][:2]
            if 75 < dx < 141 and abs(dy) < 105:
                shift(s, k, k + 3, round(dx - 143), 0)


def bypass(b, k):
    # If the hand has stopped well above the expected contact plane,
    # retreat from the fixture toward the object before resuming descent.
    if (
        b.stop
        or b.retries
        or b.lag
        or b.spec.part != "rim"
        or not hasattr(b, "fixture")
    ):
        return
    s = b.plan
    a = s[k]
    p = b.read("pos")
    if p[2] - a[2] < 120 or np.linalg.norm(p[:2] - a[:2]) > 40:
        return
    if len(b.monitor.positions) < 4 or np.ptp(b.monitor.positions[-4:]) > 4:
        return
    d = np.array(a[:2]) - b.fixture
    if np.linalg.norm(d) < 50:
        return
    axis = int(np.argmax(abs(d)))
    delta = [0, 0]
    delta[axis] = int(np.sign(d[axis]) * 14)
    shift(s, k, k + 3, *delta)
    b.events.append(["bypass", *delta])
    # First unload the jammed finger before moving sideways. Resume at the
    # rim target with the same clearance margin, spending part of the lift reserve.
    b.quick = True
    x, y = s[k][:2]
    b.drive((x, y, p[2] + 36, -1, 6), 6)
    b.drive(s[k], 6)
    b.quick = False
