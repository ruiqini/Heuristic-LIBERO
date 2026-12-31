import cv2, numpy as np
from servo import shift

PLACE = True


def plate(im, xy):
    R, G, B = im.astype("int16").transpose(2, 0, 1)
    mask = ((R - G > 22) & (G - B < 14) & (R - B > 12) & (R > 80) & (G > 44)).astype(
        "uint8"
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((4, 4), "uint8"))
    cs = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    found = []
    for c in cs:
        if len(c) < 55:
            continue
        (u, v), (a, b), t = cv2.fitEllipse(c)
        if not (
            25 < a < 51
            and 39 < b < 68
            and 0.52 < a / b < 0.97
            and np.hypot(u - xy[0], v - xy[1]) < 58
        ):
            continue
        if cv2.contourArea(c) < 0.48 * a * b:
            continue
        found.append(np.array([u, v]))
    if len(found) == 1:
        return found[0]


def receiver(b, k):
    if (
        not PLACE
        or b.stop
        or b.lag
        or b.loop.transfers.phase(k) != "transport"
        or b.width() < 0.003
    ):
        return
    if not b.loop.transfers.standalone:
        return
    if b.spec.receiver != "plate":
        return
    s = b.plan
    if abs(s[k][1] - s[0][1]) < 12 and abs(s[k][1] - 157) > 45:
        return
    base = plate(b.first, (195, 186))
    q = plate(b.image(), (195, 186))
    if q is None:
        q = partial(b.image())
    if base is None:
        base = partial(b.first)
    if q is None or base is None:
        return
    if s[k + 1][2] > 980:
        return
    # If the surface moved, measure the displacement directly to cancel calibration bias.
    motion = q - base
    if 14 < np.linalg.norm(motion) < 50:
        u, v = motion
        target = np.array([60 + v * 3.75, 157 + (u - 0.29 * v) * 2.72])
    elif b.obstacle and q[1] > 201:
        u, v = q - [195, 186]
        target = np.array([70 + v * 3.75, 155 + (u - 0.29 * v) * 2.72])
    else:
        return
    delta = np.rint(target - s[k][:2]).astype(int)
    if not 34 < np.linalg.norm(delta) < 146:
        return
    shift(s, k, k + 4, *map(int, delta))
    b.events.append(["receiver_fix", *map(int, delta)])


def partial(rgb):
    R, G, B = rgb.astype("int16").transpose(2, 0, 1)
    m = ((R - G > 20) & (G - B < 14) & (G > 68)).astype("uint8")
    m[:135] = 0
    m[:, :152] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((6, 6), "uint8"))
    cs = [
        (x + w / 2, y + h / 2)
        for x, y, w, h, n in cv2.connectedComponentsWithStats(m)[2][1:]
        if 35 <= w <= 55 and 25 <= h <= 42 and n > 170
    ]
    return np.array(cs[0]) if len(cs) == 1 else None
