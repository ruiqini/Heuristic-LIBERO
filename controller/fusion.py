"""Cross-view rim checks, receiver displacement and contact recovery."""

import numpy as np, cv2
from checks import plate, partial
from guards import rim as bowl
from control import offset
from servo import shift
from contact import package

GX, GY = 5.0, 2.7


def displace(b, k):

    if (
        b.spec.receiver != "plate"
        or b.stop
        or b.width() < 0.003
        or b.obstacle
        or b.cap - b.t < 90
    ):
        return False
    im = b.image()
    p = plate(im, (195, 186))
    if p is None:
        p = partial(im)
    if p is None:
        return False
    u, v = map(round, p)

    def blocked(frame):
        r, g, blue = (
            frame[v - 15 : v + 12, u - 13 : u + 13].astype("int16").transpose(2, 0, 1)
        )
        return int(((r > g + 10) & (g < 60) & (r < 170)).sum())

    if blocked(im) - blocked(b.first) < 110:
        return False
    # Reference the receiver itself. Approach outside the blocker and
    # move across the full footprint before backing up for release.
    x = round(60 + (v - 186) * 3.8)
    y = round(157 + (u - 195 - 0.26 * (v - 186)) * 2.7)
    b.events.append(["clear_slot", x, y])
    for dx, z, g, n in [
        (-99, 1070, 1, 13),
        (-99, 976, 1, 14),
        (110, 976, 1, 31),
        (5, 980, 1, 17),
        (5, 948, 1, 8),
        (5, 948, -1, 12),
        (5, 1110, -1, 14),
    ]:
        if b.stop:
            break
        b.drive((x + dx, y, z, g, n), n)
    return True


def stalled(b, k):
    if (
        "short_pull" not in b.events
        or b.loop.transfers.phase(k) != "lift"
        or b.stop
        or b.retries
    ):
        return False
    pos = b.read("pos")
    s = b.plan
    w = b.monitor.widths
    if (
        len(w) < 14
        or not 20 < pos[2] - s[k - 1][2] < 80
        or np.ptp(b.monitor.positions[-5:]) > 6
    ):
        return False
    if max(w[-13:]) < 29 or min(w[-18:-10]) > 17 or b.width() > 0.024:
        return False
    # A forced opening under load followed by a stalled arm calls for re-acquisition,
    # not further upward pulling. Use only the observed bowl motion.
    # On occlusion, open while rising enough to see the dropped rim.
    b.quick = True
    s = b.plan
    b.drive((*s[k - 2][:2], round(pos[2]) + 88, -1, 8), 8)
    start = bowl(b.first)
    end = bowl(b.image())
    if start is not None and end is not None:
        u, v = end - start
        dx = round(GX * v)
        dy = round(GY * u)
        if abs(dx) + abs(dy) > 100:
            dx = dy = 0
    else:
        dx, dy = -21, 0
    b.events.append(["stall_recover", dx, dy, b.cap - b.t])
    b.retries += 1
    shift(s, k - 2, k + 1, dx, dy)
    b.quick = True
    b.drive(s[k - 2], 14)
    b.drive(s[k - 1], 10)
    a = s[k]
    b.drive((*a[:2], a[2] - 25, *a[3:]), 24)
    t = s[k + 1]
    b.drive((*t[:2], t[2] - 28, *t[3:]), max(13, b.cap - b.t - 14))
    b.drive(s[k + 2], max(1, b.cap - b.t - 7))
    b.drive(s[k + 3], b.cap - b.t)
    return True


def reacquire_box(b):
    # Use a single isolated blue carton only when the local visual prior has no support.
    if b.obstacle or 0 in b.moved or len(b.plan) != 8:
        return
    if not (800 < b.plan[1][2] < 950 and b.plan[1][3] < 0):
        return
    import cv2

    R, G, B = b.first.astype(np.int16).transpose(2, 0, 1)
    mask = ((B - R > 14) & (B - G > 8) & (B > 50)).astype("uint8")
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), "uint8"))
    blobs = [
        (x + w / 2, y + h / 2)
        for x, y, w, h, n in cv2.connectedComponentsWithStats(m)[2][1:]
        if 90 < y < 210
        and 7 <= w <= 20
        and 14 <= h <= 28
        and 90 < n < 330
        and h > w * 1.12
    ]
    if len(blobs) != 1:
        return
    u, v = blobs[0]
    from vision import anchors

    _, x, y, _, g, l = anchors(b.i)[0]
    if np.hypot(u - x, v - y) < 44:
        return
    dx = round((v - y + 3) * g * 1.19)
    dy = round((u - x) * l * 1.12)
    if np.hypot(dx, dy) > 320:
        return
    shift(b.plan, 0, 4, dx, dy)
    b.moved[0] = (dx, dy)
    b.events.append(["relocalize", dx, dy])


def fixture_motion(b, k):
    if b.spec.receiver != "drawer" or b.stop or b.width() < 0.003 or b.cap - b.t < 13:
        return

    def bottom(im):
        p = (im[150:245, 9:45].max(2) < 80).mean(1)
        q = np.where(p > 0.75)[0]
        return max(q) if len(q) else 0

    v = bottom(b.image()) - bottom(b.first)
    if v < 14:
        return
    dx = round(min(140, v * 3.4))
    dy = round(-dx * 0.75)
    b.events.append(["fixture_motion", int(v)])
    a = b.plan[k]
    x = a[0] + dx
    y = a[1] + dy
    n = max(6, b.cap - b.t - 7)
    b.drive((x, y, a[2] + 60, 1, n), n)
    if not b.stop:
        b.drive((x, y, a[2], -1, 8), b.cap - b.t)


def center(b, k):
    s = b.plan
    if (
        k - 1 in b.loop.starts
        and "short_pull" in b.events
        and not b.obstacle
        and not b.reg.weak
    ):
        a = bowl(b.first)
        if a is not None:
            target = np.array([-112 + 4.6 * (a[1] - 142), 46 + 2.6 * (a[0] - 130)])
            delta = target - s[k][:2]
            if 44 < np.linalg.norm(delta) < 136:
                shift(s, k, k + 3, *np.rint(delta).astype(int))
                b.events.append("global_fix")
    if k - 4 not in b.loop.starts or len(s) != 8:
        return
    if b.width() < 0.003:
        return
    if b.obstacle:
        return
    disturbed = any(isinstance(t, list) and t[0] == "brake" for t in b.events)
    if 800 < s[1][2] < 930 and 0.03 < b.width() < 0.06 and (b.retries or disturbed):
        offset(b, k, -22, 0, 10)
    if (
        0.003 < b.width() < 0.025
        and len(s[k]) == 5
        and sum(isinstance(t, list) and t[0] == "brake" for t in b.events) >= 2
    ):
        offset(b, k, 18, -7, 18)


def inside(b, k):
    if k - 4 not in b.loop.starts or "short_pull" not in b.events or b.width() < 0.003:
        return
    # Bright protrusion in the opened tray. Land on the opposite side.
    patch = b.image()[110:151, 34:72]
    if (patch.min(2) > 130).sum() > 8:
        offset(b, k, 10, 34, 45)


def occupied(b, k):
    if k - 4 not in b.loop.starts or len(b.plan) != 8 or b.obstacle or b.width() < 0.03:
        return
    if k not in b.moved or not 800 < b.plan[1][2] < 930:
        return

    q = bowl(b.first)
    if q is None:
        return
    x, y = np.rint(q).astype(int)

    def patch(img):
        r, g, _ = (
            img[y - 19 : y + 30, x - 14 : x + 14].astype(np.int16).transpose(2, 0, 1)
        )
        return ((r - g > 12) & (g < 67)).sum()

    if patch(b.image()) - patch(b.first) < 16:
        return
    offset(b, k, 18, -10, 75)
    b.events.append("release_over_rim")


def round_part(b, im):
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(g, (5, 5), 1),
        cv2.HOUGH_GRADIENT,
        1,
        24,
        param1=65,
        param2=18,
        minRadius=13,
        maxRadius=29,
    )
    if circles is None:
        return
    blobs = []
    for x, y, r in circles[0]:
        if not (20 < x < 139 and 35 < y < 125):
            continue
        a = g[int(y) - 9 : int(y) + 9, int(x) - 9 : int(x) + 9]
        if not 65 < a.mean() < 175 or a.std() < 9:
            continue
        blobs.append((x, y, r))
    if len(blobs) != 1:
        return
    b.local_rim = tuple(map(float, blobs[0]))


def validate(b, k):
    if not hasattr(b, "local_rim") or b.loop.transfers.phase(k) != "descend":
        return
    u, v, r = b.local_rim
    # Pixel-to-mm scale at the pregrasp camera plane; desired rim grasp is offset from center.
    x, y = b.read("pos")[:2] + [38 + (76 - v) * 3.42, -5 + (79 - u) * 3.42]
    if np.hypot(u - 80, v - 78) < 16 and "global_fix" in b.events:
        dx, dy = np.rint([x - b.plan[k][0], y - b.plan[k][1]]).astype(int)
        if np.hypot(dx, dy) > 43:
            shift(b.plan, k, k + 3, int(dx), int(dy))
            b.events.append(["local_rim", int(dx), int(dy)])
    if 19.5 < r < 24 and np.hypot(u - 80, v - 78) < 14 and not b.obstacle:
        b.radius_extra = (r - 16) * 3.42


def fit(b, k):
    if b.spec.receiver != "drawer" or b.stop or b.obstacle or b.retries:
        return
    # Estimate the centre and compensate for physical rim radius in mm.
    im = b.read(True)
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 1)
    rs = cv2.HoughCircles(
        g, cv2.HOUGH_GRADIENT, 1, 24, param1=60, param2=23, minRadius=13, maxRadius=27
    )
    if rs is None:
        return
    for u, v, r in rs[0]:
        if not (24 < u < 130 and 40 < v < 110):
            continue
        a = g[int(v) - 10 : int(v) + 10, int(u) - 10 : int(u) + 10]
        if a.std() < 8 or not 65 < a.mean() < 175:
            continue
        if r > 19 and np.hypot(u - 80, v - 78) < 13:
            p = b.read("pos")
            # A wider rim moves the pinch point closer to the wrist and
            # requires more clearance over the drawer lip.
            dr = round((r - 16) * 3.42)
            d = np.rint(
                p[:2]
                + [38 - dr + (76 - v) * 3.42, -5 + (79 - u) * 3.42]
                - b.plan[k][:2]
            ).astype(int)
            if not 7 < np.linalg.norm(d) < 48:
                return
            shift(b.plan, k, k + 3, *map(int, d))
            b.radius_extra = dr
            b.events.append(["wide_rim", dr, *map(int, d)])
        return


def land(b, k):
    if (
        not hasattr(b, "radius_extra")
        or b.loop.transfers.phase(k) != "transport"
        or b.width() < 0.007
    ):
        return
    # A larger apparent radius alone may reflect a changed viewpoint. Confirm rim thickness at lift.
    if not 0.007 < b.width() < 0.017:
        return
    d = round(b.radius_extra)
    shift(b.plan, k, k + 3, -d, round(d * 1.5))
    b.events.append(["rim_payload", d])


def adapt(b, k, phase):
    if b.stop or b.spec.shared:
        return False
    if phase == "approach" and b.spec.part == "carton":
        reacquire_box(b)
    if phase == "descend":
        if b.spec.part != "spine":
            center(b, k)
        validate(b, k)
        fit(b, k)
    if phase == "transport":
        if displace(b, k):
            return True
        move(b, k)
        if b.spec.part != "spine":
            center(b, k)
        land(b, k)
        if b.spec.receiver == "drawer":
            inside(b, k)
        if b.spec.receiver == "bowl":
            aperture(b, k)
            occupied(b, k)
            eccentric(b, k)
    if phase == "lower":
        track_round(b, k)
        if b.spec.receiver == "slot":
            slot_motion(b, k)
    return False


def aperture(b, k):
    if b.spec.receiver != "bowl" or b.reg.weak or b.reg.matrix is not None:
        return
    # Preserve the grip offset after a single impact at closure.
    if (
        not b.retries
        and sum(isinstance(e, list) and e[0] == "brake" for e in b.events) == 1
    ):
        return
    if (
        k - 4 not in b.loop.starts
        or len(b.plan) != 8
        or b.obstacle
        or not 0.032 < b.width() < 0.055
    ):
        return
    s = b.plan
    if not (800 < s[k - 3][2] < 930) or k in b.moved:
        return

    uv = bowl(b.first)
    if uv is None:
        return
    u, v = uv
    # Approximate center of the dark bowl in table coordinates.
    center = np.array([-90 + 4.6 * (v - 142), 4 + 2.65 * (u - 130)])
    d = center - s[k][:2]
    if not b.width() * 500 < np.linalg.norm(d) < 46:
        return
    dx, dy = np.rint(d).astype(int)
    offset(b, k, dx, dy, 0)
    b.events.append(["aperture", int(dx), int(dy)])


def eccentric(b, k):
    flow = b.loop.transfers
    if (
        flow.phase(k) != "transport"
        or b.stop
        or b.obstacle
        or not 0.033 < b.width() < 0.055
    ):
        return
    if b.spec.receiver != "bowl":
        return
    # Only the calibrated package and round support use this projection.
    uv = package(b.first)
    dest = bowl(b.first)
    if uv is None or dest is None or b.reg.matrix is not None:
        return
    u, v = uv
    if not (
        153 < u < 184 and 151 < v < 169 and 124 < dest[0] < 138 and 136 < dest[1] < 149
    ):
        return
    obj = np.array(
        [-60 + 4.6 * (v - 157.5), 118 + 3.25 * (u - 165.5 - 0.20 * (v - 157.5))]
    )
    support = np.array([-90 + 2.5 * (dest[1] - 142), 3.1 * (dest[0] - 130)])
    grasp = np.array(b.plan[k - 3][:2], float)
    if b.retries:
        grasp = b.read("pos")[:2]
    eccentricity = obj - grasp
    if abs(eccentricity[0]) > 45 or abs(eccentricity[1]) > 27:
        return
    # Closure centers the carton along the jaw axis only.
    target = support - [eccentricity[0], 0.0]
    if k in b.moved:
        return
    correction = target - b.plan[k][:2]
    if not 18 < np.linalg.norm(correction) < 55:
        return
    dx, dy = map(round, correction)
    shift(b.plan, k, k + 4, dx, dy)
    b.events.append(["center_load", dx, dy])


def side(b):
    if not b.obstacle or 0 not in b.loop.starts or "overhead" not in b.events:
        return
    bins = walls(b.first)
    if not bins:
        return
    x, y, w, h, n = bins[0]
    _, cx, cy, *_ = anchors(b.i)[0]
    if not (x + w * 0.5 < cx < x + w + 8 and y <= cy <= y + h):
        return
    if b.spec.receiver != "plate":
        return
    theta = -0.78
    for k in range(8):
        a = b.plan[k]
        b.plan[k] = (*a[:4], 0, theta, a[-1])


from vision import walls, anchors


def reseat(b, k, phase):
    if b.stop or b.retries or b.spec.part != "rim":
        return
    s = b.plan
    if (
        phase == "close"
        and not b.loop.transfers.standalone
        and b.width() > 0.054
        and not b.lag
    ):
        if b.cap - b.t < 92:
            return
        b.drive(s[k + 1][:3] + (-1,) + s[k][4:], 12)
        b.drive(s[k - 1], 13)
        b.drive(s[k], 12)
        b.retries += 1
        for j, t in zip(range(k + 1, k + 4), (32, 20, 17)):
            s[j] = (*s[j][:-1], t)
        b.events.append("reclose")
    if (
        phase != "lift"
        or not b.loop.transfers.standalone
        or b.width() > 0.0028
        or not 70 <= b.cap - b.t < 87
    ):
        return
    _, cx, cy, *_ = anchors(b.i)[0]
    if (
        cv2.absdiff(b.im, b.gray(b.image()))[
            cy - 10 : cy + 10, cx - 10 : cx + 10
        ].mean()
        > 24
    ):
        return
    # The rim is still under the observed pick point. Skip the redundant approach.
    x, y = s[k - 3][:2]
    picks = [(x, y - 6, *a[2:-1], t) for a, t in zip(s[k - 2 : k + 1], [24, 12, 19])]
    place = [(*a[:-1], t) for a, t in zip(s[k + 1 :], [32, 18, 5])]
    b.retries += 1
    b.events.append("short_retry")
    for a in b.loop.reserve(picks + place):
        if b.stop:
            break
        b.drive(a, a[-1])


import numpy as np, cv2
from recovery import compress


def edge(rgb):
    # Isolate an upper edge by its projected length and thickness.
    mask = (rgb.max(2) < 100).astype("uint8")
    mask[:12] = 0
    mask[137:] = 0
    opts = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        (u, v), (w, h), angle = cv2.minAreaRect(c)
        if min(w, h) < 6 or not (25 < max(w, h) < 56 and min(w, h) < 18):
            continue
        if not (8 < u < 152 and 18 < v < 129) or cv2.contourArea(c) < 0.58 * w * h:
            continue
        yaw = np.deg2rad(-angle if h > w else 90 - angle)
        if abs(yaw) > 1.22:
            continue
        opts.append((u, v, yaw))
    return opts[0] if len(opts) == 1 else None


def retry(b, k):
    if (
        b.loop.transfers.phase(k) != "lift"
        or b.retries
        or b.stop
        or b.width() > 0.003
        or b.cap - b.t < 219
    ):
        return False
    s = b.plan
    p = b.read("pos")
    if p[2] < 1080:
        return False
    # Observe from a repeatable wrist pose before making another descent.
    x, y = s[k][:2]
    b.drive((x, y, 1240, -1, 19), 19)
    if b.stop:
        return False
    rgb = b.read(True)
    b.views += 1
    est = search_edge(b, rgb)
    if est is None:
        return False
    u, v, yaw = est
    p = b.read("pos")
    x, y = np.rint(p[:2] + np.array([99 - v, 79 - u]) * 2.88).astype(int)
    if np.linalg.norm(p[:2] - [x, y]) > 176:
        return False
    b.events.append(["edge_retry", int(x), int(y), round(yaw, 2)])
    b.retries += 1
    for z, g, n in [(1190, -1, 24), (978, -1, 36), (978, 1, 16), (1215, 1, 34)]:
        b.drive((x, y, z, g, 0, yaw, n), n)
        if b.stop:
            return True
    b.holding = b.width() > 0.003
    b.lost = not b.holding
    for j in range(k + 1, len(s)):
        a = s[j]
        s[j] = (*a[:4], 0, 0, a[-1])
    s[k + 1 :] = compress(s[k + 1 :], b.cap - b.t)
    return True


def search_edge(b, im):
    found = edge(im)
    if found is not None:
        return found
    # An object that moved out of view may be on the way to the receiver.
    # Move the wrist parallel to the table, scan again with the jaws open.
    p = b.read("pos")
    target = b.plan[4][:2]
    d = np.array(target) - p[:2]
    if np.linalg.norm(d) < 170:
        return
    x, y = p[:2] + d * 137 / np.linalg.norm(d)
    b.drive((x, y, 1240, -1, 23), 23)
    if b.stop:
        return
    b.views += 1
    im = b.read(True)
    # Reduce sensitivity to the shadow adjacent to the fixture edge.
    b.events.append("scan_corridor")
    return edge(im)


from skills import drift
from vision import project


def rescan(b, k):
    if b.spec.receiver != "bowl" or k not in b.loop.starts or b.obstacle:
        return
    for h, x, y, r, g, l in anchors(b.i):
        if h != k + 4:
            continue
        if h not in b.moved:
            continue
        score, u, v = drift(b.first, b.image(), x, y, min(r, 14))
        if score < 0.66 or np.hypot(u, v) < 8:
            continue
        dx, dy = project(x, g, l, u, v)
        ox, oy = b.moved[h]
        if np.hypot(ox + dx, oy + dy) <= 23:
            b.correct = (h, -ox, -oy)


def move(b, k):
    if getattr(b, "correct", (-1,))[0] != k or b.width() < 0.002:
        return
    s = b.plan
    h, dx, dy = b.correct
    _, x, y, r, g, l = next(a for a in anchors(b.i) if a[0] == h)
    patch = b.image()[y - 13 : y + 12, x - 13 : x + 13].astype(np.int16)
    change = (patch[:, :, 0] - patch[:, :, 1] > 16) & (patch[:, :, 1] < 95)
    if change.sum() < 36:
        return
    b.events.append(["recheck", dx, dy])
    shift(s, k, k + 4, dx, dy)
    a = s[k]
    c = s[k + 1]
    # Open-sided lateral sweep. Preserve more clearance for a wide carried rim.
    wide = b.spec.part == "rim"
    depth = 28 if wide else -12
    reach = 32 if wide else 25
    start = (c[0] - 102, c[1])
    b.drive((*start, *a[2:]), 23)
    b.drive((*start, c[2] + depth, *c[3:]), 20)
    b.drive((c[0] + reach, c[1], c[2] + depth, *c[3:]), 23)
    s[k] = (*c[:-1], 7)
    s[k + 1] = (*c[:-1], 4)


def slot_motion(b, k):
    # The left corner of the tall dark receiver remains visible during descent.
    if b.spec.receiver != "slot" or b.width() < 0.004 or b.obstacle or b.stop:
        return

    def corner(im):
        mask = (im.max(2) < 52).astype("uint8")
        mask[:75] = 0
        mask[161:] = 0
        mask[:, 165:] = 0
        a = cv2.connectedComponentsWithStats(mask)[2][1:]
        q = [x for x, y, w, h, n in a if n > 4000 and w > 90 and h > 42 and x > 8]
        if len(q) == 1:
            return q[0]

    a = corner(b.first)
    z = corner(b.image())
    if a is None or z is None or not 24 < z - a < 49:
        return
    dy = round((z - a) * 2.8)
    # Diagonal displacement, with room for the rotated rear wall.
    from skills import RECIPES

    x, y = RECIPES[b.i][-1].destination[1:]
    x -= round(1.45 * dy)
    y += dy + 18
    s = b.plan
    dx, dy = x - s[k][0], y - s[k][1]
    if np.hypot(dx, dy) < 25:
        return
    b.events.append(["track_slot", dx, dy])
    shift(s, k, k + 3, dx, dy)
    t = s[k]
    s[k] = (*t[:2], t[2] + 50, *t[3:])
    b.drive((*s[k][:2], s[k - 1][2] + 60, *t[3:]), 14)
    return True


def track_round(b, k):
    if b.spec.receiver != "bowl" or b.stop or b.width() < 0.025 or b.obstacle:
        return
    start = bowl(b.first)
    end = bowl(b.image())
    if start is None or end is None:
        return
    u, v = end - start
    if abs(u) + abs(v) < 16 or np.hypot(u, v) > 42:
        return
    goal = np.array([-90.0, 0.0]) + [v * 4.65, u * 3.35]
    d = goal - b.plan[k][:2]
    if 22 < np.linalg.norm(d) < 170:
        dx, dy = map(round, d)
        shift(b.plan, k, k + 3, dx, dy)
        b.events.append(["track_rim", dx, dy])
