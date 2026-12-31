import numpy as np, cv2


def lid(im):
    _, _, stats, c = cv2.connectedComponentsWithStats((im.max(2) < 78).astype("uint8"))
    pts = []
    for (x, y, w, h, n), (u, v) in zip(stats[1:], c[1:]):
        if not (
            13 <= w <= 40
            and 13 <= h <= 40
            and 37 < u < 123
            and 48 < v < 147
            and n > 0.52 * w * h
            and 0.62 < w / h < 1.6
            and y + h < 160
        ):
            continue
        roi = im[max(y - 7, 0) : y + h + 7, x - 7 : x + w + 7]
        if (roi.min(2) > 121).mean() < 0.21:
            continue
        pts.append([u, v, (w + h) / 2])
    if len(pts) == 1:
        return np.array(pts[0])


from servo import shift


def sample(b):
    if b.stop:
        return
    im = b.read(True)
    b.views += 1
    b.history.append((b.t, b.read("pos").copy(), 1000 * b.width(), lid(im), spout(im)))


def estimate(history):
    pts = [a for a in history if a[3] is not None and 20 <= a[3][2] <= 38]
    if len(pts) < 2 or pts[-1][0] != history[-1][0]:
        return
    pts = pts[-4:]
    u, v, size = np.median([a[3] for a in pts], axis=0)

    # Project cap displacement with its diameter, using the local grasp axes.
    def offset(z):
        x, y, d = z
        return np.array(
            [(x - 91) * 18 / d, 15 + (116 - y) * 8 / d, 18 * 70 * (1 / 30 - 1 / d) - 43]
        )

    xy = np.array([offset(a[3]) for a in pts])
    delta = np.linalg.norm(xy[-1] - xy[0])
    noise = np.max(np.linalg.norm(xy - np.median(xy, 0), axis=1))
    width = np.array([a[2] for a in pts])
    baseline = np.linalg.norm(pts[-1][1] - pts[0][1])
    confidence = (
        min(1, len(pts) / 3)
        * min(1, baseline / 48)
        * np.exp(-noise / 8 - np.ptp(width) / 12)
    )
    return np.median(xy, 0), delta, confidence


def start(b):
    b.history = []
    sample(b)


def update(b, k, phase):
    if not b.spec.shared or b.stop:
        return
    if phase == "lift":
        settle(b, k)
        start(b)
    if phase not in ("transport", "lower") or not hasattr(b, "history"):
        return
    sample(b)
    est = estimate(b.history)
    if k == b.anchor + 4:
        # Aperture settles after initial contact. During occlusion, retain an
        # ambiguous support hypothesis for a broad body grip.
        window = [a[2] for a in b.history[-4:]]
        b.roll_possible = np.median(window) > 1.5 * b.spec.radius
        if phase == "transport":
            b.events.append(
                [
                    "load",
                    round(float(np.median(window)), 1),
                    round(float(np.ptp(window)), 1),
                ]
            )
    if (
        phase == "transport"
        and k > b.anchor + 4
        and not getattr(b, "busy", 0)
        and getattr(b, "roll_possible", False)
    ):
        return
    if est is None:
        if phase == "transport":
            fallback(b, k)
        return
    off, slip, conf = est
    tilt = np.degrees(np.arctan2(np.linalg.norm(off[:2]), 75))
    if tilt > 23 or slip > 5:
        conf = 0
    b.events.append(
        [
            "relative",
            k,
            *map(round, off),
            round(slip, 1),
            round(conf, 2),
            round(tilt, 1),
        ]
    )
    if phase != "transport" or k == b.anchor + 4 or conf < 0.5 or b.width() < 0.045:
        return
    if hasattr(b, "factor") or hasattr(b, "displacement"):
        return
    s = b.plan
    r = b.spec.radius
    center = b.center + [-4, 0]
    pref = s[k][:2] - center + off[:2]
    target = pref.copy()
    # Uncertain occupied side and an eccentric load: reserve both axes.
    if not getattr(b, "busy", 0) or (b.busy > 0 and getattr(b, "last_width", 0) < 20):
        target = np.array([1, 1]) * 1.32 * r
    elif hasattr(b, "elevation"):
        target = np.clip(pref, -1.30 * r, 1.30 * r)
    elif getattr(b, "busy", 0) > 0 and getattr(b, "wide", False):
        target = np.array([-1.38, 1.24]) * r
    elif np.max(abs(pref)) > 1.72 * r and not hasattr(b, "wall_top"):
        target = np.clip(pref, -1.36 * r, 1.36 * r)
    d = np.rint(target - pref).astype(int)
    if max(abs(d)) >= 5:
        shift(s, k, k + 4, *map(int, d))
        b.events.append(["replan", *map(int, d)])


def stable(history):
    # When the lid is clipped the spout often remains visible. Track it
    # in the moving camera, requiring agreement with the aperture trace.
    f = [(p, w, x) for _, p, w, _, x in history if x is not None]
    if len(f) < 3:
        return False
    p, w, x = zip(*f[-4:])
    return (
        min(w) > 45
        and np.ptp(w) < 4
        and np.linalg.norm(p[-1] - p[0]) > 48
        and np.max(np.ptp(x, axis=0)) < 6
    )


def spout(im):
    mask = (im.min(2) > 137) & (np.ptp(im, 2) < 45)
    y, x = np.where(mask[42:143, 45:116])
    if len(y) < 360:
        return
    top = np.percentile(y, 5)
    near = x[y <= top + 6]
    if len(near) < 8 or top < 3:
        return
    return np.array([np.median(near), top])


def fallback(b, k):
    if (
        k <= b.anchor + 4
        or b.stop
        or hasattr(b, "factor")
        or b.width() < 0.045
        or hasattr(b, "displacement")
    ):
        return
    if not stable(b.history):
        return
    r = b.spec.radius
    s = b.plan
    if b.busy == 0 or (b.busy > 0 and getattr(b, "last_width", 0) < 20):
        # Last stable top pinch predicts an upright rather than a rolled neighbor.
        dest = np.array([1.35, 1.30]) * r
    elif b.busy > 0 and getattr(b, "wide", False):
        dest = np.array([-1.4, 1.15]) * r
    elif hasattr(b, "elevation"):
        dest = np.array([1.25, -1.18]) * r
    else:
        return
    d = np.rint(b.center + [-4, -15] + dest - s[k][:2]).astype(int)
    shift(s, k, k + 4, *map(int, d))
    b.events.append(["stable", *map(int, d)])


def settle(b, k):
    if b.stop or b.retries or b.cap - b.t < 95 or k <= b.anchor + 3:
        return
    w = b.monitor.widths[-7:]
    if len(w) < 7 or min(w) < 76 or min(np.diff(w)) <= 0:
        return
    # A delayed reversal is still opening the fingers. Wait to lift.
    n = min(32, b.cap - b.t - 66)
    for j in range(n):
        if b.stop or b.width() < 0.069:
            break
        b.drive(b.plan[k - 1], 1)
    if b.stop:
        return
    a = b.plan[k]
    b.plan[k] = (*a[:-1], min(15, a[-1]))
    b.events.append(["settle", j])
