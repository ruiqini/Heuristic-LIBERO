import cv2, numpy as np
from vision import anchors, walls, detect, CUPS, project
from skills import drift
from scene import WRIST, COLOR, THRESHOLD


def shift(s, start, end, dx, dy):
    for k in range(start, min(len(s), end)):
        x, y, *p = s[k]
        s[k] = (x + dx, y + dy, *p)


def observe(bot):
    i = bot.i
    s = bot.plan
    bot.moved = {}
    obstacle(bot)
    if bot.obstacle:
        return
    for k, (dx, dy, score, u, v) in detect(i, bot.first).items():
        if (
            k == 0
            and score < 0.735
            and abs(dx) + abs(dy) > 100
            and (score < 0.68 or max(abs(dx), abs(dy)) < 130)
        ):
            continue
        if max(abs(dx), abs(dy)) < THRESHOLD.get(bot.spec.receiver, 0):
            continue
        if k > 0 and score < 0.75 and abs(dx) + abs(dy) < 55:
            continue
        if bot.spec.shared and k == anchors(i)[0][0] and score <= 0.78:
            continue
        if bot.spec.part == "spine" and k == 0:
            if abs(dx) + abs(dy) < 85:
                continue
            x, y = s[0][:2]
            dx += -213 - x
            dy += 155 - y
        # Propagate a changed fixture centre to each transfer into that fixture.
        targets = range(k, len(s), 8) if k == anchors(i)[1][0] else [k]
        for h in targets:
            shift(s, h, h + 4, dx, dy)
        bot.moved[k] = (dx, dy)


def box_center(i, rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    if COLOR.get(i) == "dark":
        return spine(rgb)
    elif COLOR.get(i) == "blue":
        mask = (b > r + 14) & (b > g + 8) & (b > 54)
    else:
        mask = (r > b + 24) & (r > g + 17) & (r > 58) & (g < 150)
    mask[:42] = False
    mask[131:] = False
    m = cv2.morphologyEx(
        mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((5, 5), "uint8")
    )
    contours = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    fits = []
    for c in contours:
        (x, y), (a, b), angle = cv2.minAreaRect(c)
        if (
            7 < min(a, b) < 26
            and 15 < max(a, b) < 40
            and 90 < cv2.contourArea(c) < 760
            and 52 < y < 123
        ):
            fits.append((abs(x - 80) + abs(y - 95), x, y))
    return min(fits)[1:] if fits else None


def bowl_center(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    arcs = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (5, 5), 1),
        cv2.HOUGH_GRADIENT,
        1,
        24,
        param1=68,
        param2=24,
        minRadius=18,
        maxRadius=26,
    )
    if arcs is None:
        return
    fits = []
    for x, y, r in arcs[0]:
        if y < 59 or y > 120 or x < 21 or x > 139:
            continue
        a = gray[round(y) - 12 : round(y) + 12, round(x) - 12 : round(x) + 12]
        if a.mean() < 166 and a.std() > 17:
            fits.append((abs(x - 61) + abs(y - 99), x, y))
    return min(fits)[1:] if fits else None


def wrist(bot):
    if not bot.loop.transfers.standalone:
        return
    i = bot.i
    im = bot.read(True)
    bot.views += 1
    bowl = bot.spec.part == "rim"
    uv = bowl_center(im) if bowl else box_center(i, im)
    if uv is None:
        bot.events.append("wrist_uncertain")
        return
    x, y = uv
    tx, ty, g = WRIST[i]
    if not bowl and 800 < bot.plan[1][2] < 950 and not bot.obstacle and x >= 82:
        tx += 6
    ex, ey = bot.read("pos")[:2] - np.array(bot.plan[0][:2])
    dx, dy = round(float((ty - y) * g + ex)), round(float((tx - x) * g + ey))
    if not (15 if 0 in bot.moved else 21) < abs(dx) + abs(dy) < 115:
        return
    shift(bot.plan, 0, 4, dx, dy)
    bot.events.append("aligned")
    if max(abs(dx), abs(dy)) <= 30:
        return
    before = bot.read("pos").copy()
    bot.drive(bot.plan[0], 8)
    if bot.stop:
        return
    after = bot.read("pos")
    im = bot.read(True)
    bot.views += 1
    second = bowl_center(im) if bowl else box_center(i, im)
    if second is None or abs(after[2] - before[2]) > 18:
        return
    delta = (after - before)[:2]
    pix = (np.array(second) - np.array(uv))[::-1]
    if np.linalg.norm(pix) < 6:
        return
    gain = float(delta @ pix / (pix @ pix))
    if not 1.5 < gain < 3.8 or np.linalg.norm(delta - pix * gain) > 15:
        return
    err = np.array([ty - second[1], tx - second[0]])
    rem = np.rint(err * gain + after[:2] - np.array(bot.plan[0][:2])).astype(int)
    if 7 < np.linalg.norm(rem) < 24 and np.linalg.norm(err) < 0.8 * np.hypot(
        ty - y, tx - x
    ):
        shift(bot.plan, 0, 4, int(rem[0]), int(rem[1]))


def raise_by(plan, ks, z):
    for k in ks:
        x, y, h, *q = plan[k]
        plan[k] = (x, y, h + z, *q)


def clearance(bot):
    i = bot.i
    s = bot.plan
    if bot.obstacle:
        return
    blue = walls(bot.read())
    bot.views += 1
    if not blue or blue[0][-1] < 260:
        return
    bot.events.append("detour")
    bot.tall_wall = blue[0][3] * 3 >= 256
    bot.broad = blue[0][4] > 1200 and blue[0][2] > 40
    bot.obstacle = True
    a = s[4]
    rise = bot.spec.travel
    bot.drive((*s[3][:2], s[3][2] + rise, *s[3][3:]), 18)
    raise_by(s, [4], rise)


def obstacle(bot):
    bot.obstacle = False
    i = bot.i
    s = bot.plan
    blue = walls(bot.first)
    if not blue:
        return
    x, y, w, h, n = blue[0]
    if n < 280:
        return
    bot.obstacle = True
    if n > 2850:
        bot.events.append("occluded")
        return
    if bot.spec.shared:
        return
    if bot.spec.receiver == "drawer":
        raise_by(s, range(6), 4 * h)
        raise_by(s, [9, 10, 11, 12], 4 * h)
        shift(s, 0, 6, 34, 0)
        shift(s, 10, 13, 34, 0)
    elif w >= 40 and (bot.spec.part != "rim" or (y > 155 and h < 75)):
        raise_by(s, range(3, 8), min(h * 4, 105) if bot.spec.part == "rim" else 4 * h)
        if bot.spec.receiver == "basket":
            raise_by(s, [3, 4], 65)
    else:
        raise_by(s, [3, 4], bot.spec.travel + 20)
        for k in (3, 4):
            s[k] = (*s[k][:-1], s[k][-1] + 10)


def spine(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cs = cv2.findContours(
        (gray < 94).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    fits = []
    for c in cs:
        (x, y), (w, h), theta = cv2.minAreaRect(c)
        if (
            10 < x < 149
            and 30 < y < 119
            and 26 < max(w, h) < 56
            and 5 < min(w, h) < 22
            and cv2.contourArea(c) > 155
        ):
            fits.append((abs(x - 74) + abs(y - 100), x, y))
    return min(fits)[1:] if fits else None


def drawer(bot):
    im = bot.read(True)
    bot.views += 1
    import fusion

    fusion.round_part(bot, im)
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    cs = cv2.HoughCircles(
        cv2.GaussianBlur(g, (5, 5), 1),
        cv2.HOUGH_GRADIENT,
        1,
        25,
        param1=68,
        param2=22,
        minRadius=14,
        maxRadius=20,
    )
    if cs is None:
        return
    for x, y, r in cs[0]:
        if not (21 < x < 101 and 43 < y < 115):
            continue
        patch = g[round(y) - 11 : round(y) + 11, round(x) - 11 : round(x) + 11]
        if patch.std() < 14 or patch.mean() > 180:
            continue
        p = bot.read("pos")
        xy = p[:2] + np.array([38 + (76 - y) * 3.42, -5 + (79 - x) * 3.42])
        dx, dy = np.rint(xy - np.array(bot.plan[7][:2])).astype(int)
        if (
            24 < abs(dx) + abs(dy) < 190
            and not (abs(dy) < 0.3 * abs(dx) and abs(dx) > 70)
            and not bot.obstacle
        ):
            gain = 0.7 if np.hypot(dx, dy) < 115 else 1
            shift(bot.plan, 7, 10, int(dx * gain), int(dy * gain))
        return


THETA = 1.57


def grip(b):
    if b.obstacle or 0 in b.moved or b.reg.matrix is not None:
        return
    for k, x, y, r, g, l in anchors(b.i):
        if k:
            continue
        roi = b.first[y - 22 : y + 22, x - 22 : x + 22].astype(np.int16)
        R, G, B = roi.transpose(2, 0, 1)
        for m in [(R - G > 33) & (R - B > 33), (G - R > 8) & (G - B > 8)]:
            for u, v, w, h, n in cv2.connectedComponentsWithStats(m.astype("uint8"))[2][
                1:
            ]:
                if not (
                    18 <= w < 36
                    and w > 1.72 * h
                    and 80 < n < 280
                    and abs(v + h / 2 - 22) < 10
                    and abs(u + w / 2 - 22) < 8
                ):
                    continue
                b.axis = True
                s = b.plan
                for j in range(4):
                    a = s[j]
                    s[j] = (
                        a[0] - 6,
                        a[1],
                        a[2] + (3 if j in (1, 2) else 0),
                        a[3],
                        0,
                        THETA,
                        a[-1],
                    )
                return


OFF, TIME = 86, 24


def setup(b):
    if not b.obstacle or "overhead" not in b.events or 0 not in b.loop.starts:
        return
    a = anchors(b.i)
    if len(a) < 2:
        return
    x, y, w, h, n = walls(b.first)[0]
    _, cx, cy, r, g, l = a[0]
    if not 0 < cx - x - w * 0.5 < 62 or abs(cy - y - h * 0.5) > 78:
        return
    s = b.plan
    if (cx, cy) in CUPS.values():
        shift(s, 0, 8, 0, OFF)
        s[4] = (*s[4][:-1], TIME)


def locate(b):
    if "short_pull" not in b.events:
        return
    img = b.first[72:203, :108].astype(np.int16)
    m = (np.ptp(img, axis=2) < 13) & (img.min(2) > 44) & (img.max(2) < 112)
    parts = cv2.connectedComponentsWithStats(m.astype("uint8"))[2][1:]
    cs = [
        (x, y + 72, w, h, n)
        for x, y, w, h, n in parts
        if x > 40 and y > 5 and h > 15 and w < 37 and n > 90
    ]
    if not cs:
        return
    x, y, w, h, n = min(cs, key=lambda a: a[1])
    dv = y - 118
    if abs(dv) < 6 or abs(dv) > 42:
        return
    s = b.plan
    z = round(-dv * 3.5) if dv < 0 else 0
    dx = round(dv * 3.5) if dv > 0 else 0
    dy = round((x - 63 + dv * 0.18) * 2.9) if dv > 0 else 0
    if b.obstacle:
        dx -= 34
        z -= s[2][2] - 1089
    for j in [0, 1, 2, 3, 4, 5, 10, 11, 12]:
        if j >= len(s):
            continue
        a = s[j]
        tx = dx
        if dv > 0 and j >= 4:
            tx += 29
        if j > 5:
            tx = round(tx * 0.8)
        tz = z if j and j != 10 else max(z, 0)
        s[j] = (a[0] + tx, a[1] + dy - (4 if j in (2, 3) else 0), a[2] + tz, *a[3:])


def check(b, k):
    if "short_pull" not in b.events or k != 6:
        return
    im = b.image()
    dark = im.max(2) < 57
    patch = dark[115:146, 78:100].mean()
    if patch < 0.22 and b.cap - b.t > 165:
        s = b.plan
        for j, n in zip([1, 2, 3, 4, 5], [8, 15, 7, 14, 7]):
            a = s[j]
            b.drive((a[0], a[1] - 20, a[2], *a[3:]), n)
        s[k:] = b.loop.reserve(s[k:])


BACK, SIDE, DZ, FINAL = 92, 0, 18, 14
