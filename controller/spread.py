import numpy as np, cv2
from servo import shift
from guards import marker


def occupied(b):
    im = b.image().astype(np.int16)
    p = marker(b.first)
    if p is None:
        p = (66, 154, 0)
    u, v = map(round, p[:2] + getattr(b, "displacement", np.zeros(2)))
    crop = im[max(0, v - 68) : v + 22, max(0, u - 48) : u + 48]
    if not crop.size:
        return 0
    neutral = (crop.min(2) > 137) & (np.ptp(crop, 2) < 42)
    for x, y, w, h, n in cv2.connectedComponentsWithStats(
        (crop.max(2) < 65).astype("uint8")
    )[2][1:]:
        if 7 < n < 58 and 3 <= w <= 10 and 3 <= h <= 12 and y < 56:
            if (
                neutral[max(0, y - 5) : y + h + 5, max(0, x - 7) : x + w + 7].mean()
                > 0.20
            ):
                return -1
    base = b.first[max(0, v - 68) : v + 22, max(0, u - 48) : u + 48]
    ys = np.where(neutral & (np.max(abs(crop - base), 2) > 35))[0]
    if len(ys) > 85:
        return 1 if np.median(ys) > 59 else -1
    return 0


def arrange(b, k, phase):
    if len(b.loop.starts) < 2 or b.stop:
        return
    s = b.plan
    first = b.loop.starts[0]
    if phase == "release" and k == first + 6:
        b.last_width = b.width() * 1000
    if phase == "approach" and k == first:
        b.center = np.mean([s[h + 4][:2] for h in b.loop.starts], 0)
        if s[k][0] > b.spec.margin * 0.8:
            shift(s, k, k + 4, -6, 0)
            for j in range(k, k + 8):
                a = s[j]
                s[j] = (*a[:5], a[5] - 0.08, a[-1])
    if phase == "approach" and k > first:
        b.support_votes = [occupied(b)]
    if phase == "descend" and k > first + 1:
        votes = b.support_votes + [occupied(b)]
        # Keep the latest estimate unless two prior views agree against it.
        b.busy = votes[0] if len(votes) > 2 and votes[0] == votes[1] != 0 else votes[-1]
        from posture import silhouette

        state = silhouette(b.first, b.image())
        if state is not None and not hasattr(b, "displacement"):
            v, top, u = state
            # When gripping the body, an upright silhouette can disappear as it rolls.
            if (
                v > -17
                and top > -32
                and getattr(b, "last_width", 0) > 1.5 * b.spec.radius
            ):
                b.busy = 1
            elif v < -24 and top < -34:
                b.busy = -1
            b.events.append(["posture", round(v), round(top), b.busy])
        b.events.append(["votes", *votes, b.busy])
    if phase != "transport" or b.width() < 0.003:
        return
    from control import offset

    if getattr(b, "lead_shift", 0) >= 8:
        offset(b, k, -20, -4 if k == first + 4 else 4, -18)
        a = s[k + 1]
        s[k + 1] = (*a[:-1], a[-1] + 5)
    if k == first + 4:
        return
    r = b.spec.margin - round(0.28 * b.spec.radius)
    center = b.center + [-4, 0]
    if hasattr(b, "displacement"):
        # Equal clearance to the two axes when the support moved under the hand.
        if not b.busy:
            b.busy = 1
        y = round(r / np.sqrt(2)) - 15
    elif not b.busy:
        return
    else:
        y = s[k][1] - center[1] - (10 if b.busy < 0 else 0)
    if abs(y) + 15 > r:
        return
    x = -b.busy * np.sqrt(max(0, r * r - (y + 15) ** 2))
    delta = list(map(round, center + [x, y] - s[k][:2]))
    shift(s, k, k + 4, *delta)
    b.events.append(["free_side", b.busy, *delta])


def grasp(b, k, phase):
    if phase != "descend" or b.spec.part != "knob" or b.lag or b.reg.weak:
        return
    s = b.plan
    if b.read("pos")[0] - s[k][0] >= b.spec.radius * 0.2 and k == b.loop.starts[0] + 1:
        for j in (k, k + 1):
            p = s[j]
            s[j] = (*p[:2], p[2] + 48, *p[3:])
        b.events.append("pinch")


from recovery import compress


def slipping(w):
    return len(w) >= 5 and 3 <= w[-1] < 10 and max(w[:-3]) > 20 and w[-1] < w[-4] - 1


def reacquire(b, k, early=False):
    if (
        b.stop
        or b.retries
        or b.lag
        or (not early and b.width() > 0.003)
        or b.cap - b.t < 82
    ):
        return False
    s = b.plan
    a = s[k]
    p = b.read("pos")
    if p[2] < 1060:
        return False
    plane = a[2] - 40
    if early:
        b.events.append("slipping")
    previous = [p[:2] + d for n, d in observe(b, p)]
    b.drive((*p[:2], plane, -1, *a[4:]), 8)
    p = b.read("pos")
    peaks = observe(b, p)
    prior = [q - p[:2] for q in previous]
    if prior:
        for n, d in peaks:
            if min(np.linalg.norm(d - q) for q in prior) < 12:
                peaks = [(n, d)]
                break
        if not peaks and len(prior) == 1:
            peaks = [(1, prior[0])]
    if not peaks or len(peaks) > 1 and peaks[1][0] > 0.65 * peaks[0][0]:
        return False
    d = peaks[0][1]
    goal = np.rint(p[:2] + d).astype(int)
    b.retries += 1
    b.events.append(["reacquired", k, *map(round, d)])
    final = k + 5 >= len(s)
    n = max(1, round(max(abs(d)) / 10))
    b.quick = (
        final
        and b.cap - b.t < n + 50 + np.linalg.norm(goal - s[k + 1][:2], np.inf) / 12.5
    )
    z = s[k - 2][2]
    for height, g, ticks in [
        (plane, -1, n),
        (z, -1, 12 if b.quick else 15),
        (z, 1, 9 if b.quick else 12),
        (a[2], 1, 7 if b.quick else 9 if final else 16),
    ]:
        b.drive((*goal, height, g, *a[4:]), ticks)
    if final:
        for j, t in enumerate([max(1, b.cap - b.t - 11), 8, 3], k + 1):
            s[j] = (*s[j][:-1], t)
    else:
        s[k + 1 : k + 5] = compress(s[k + 1 : k + 5], 73)
    return True


def observe(b, p):
    im = b.read(True)
    b.views += 1
    _, _, boxes, centres = cv2.connectedComponentsWithStats(
        (im.max(2) < 80).astype("uint8")
    )
    peaks = []
    for (x, y, w, h, n), (u, v) in zip(boxes[1:], centres[1:]):
        if not (
            6 <= w <= 16
            and 6 <= h <= 17
            and n > 0.55 * w * h
            and 15 < u < 145
            and 16 < v < 142
        ):
            continue
        if (im[y - 6 : y + h + 6, x - 6 : x + w + 6].min(2) > 150).mean() < 0.34:
            continue
        d = (2.04 + (p[2] - 1160) * 0.009) * np.array([u - 80, 104 - v]) + [0, 10]
        if np.linalg.norm(d) < 110:
            peaks.append((n, d))
    peaks.sort(key=lambda q: -q[0])
    return peaks
