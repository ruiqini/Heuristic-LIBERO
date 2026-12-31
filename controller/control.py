import cv2, numpy as np
from scene import describe
from vision import anchors, walls, project
from skills import drift
from servo import shift, raise_by


def setup(b):
    s = b.plan
    if b.loop.starts and b.loop.starts[0] > 0:
        start = b.loop.starts[0]
        for j in range(1, start):
            x, y, z, g, *q = s[j]
            prev = s[j - 1]
            if (
                g > 0
                and prev[3] > 0
                and np.linalg.norm(np.subtract([x, y], prev[:2])) > 90
                and abs(z - prev[2]) < 12
            ):
                s[j] = (x, y - 30, z, g, *q)
                if j + 1 < start:
                    a = s[j + 1]
                    s[j + 1] = (a[0], a[1] - 32, *a[2:])
                for h in b.loop.starts:
                    shift(s, h + 4, h + 8, 0, -19)
                b.events.append("short_pull")
    if b.obstacle and "occluded" not in b.events:
        for h in b.loop.starts:
            a = s[h]
            if h == 0:
                s[h] = (*a[:2], a[2] + 132, *a[3:-1], a[-1] + 9)
                a = s[h + 1]
                s[h + 1] = (*a[:-1], a[-1] + 6)
            b.events.append("overhead")


def before(b, k):
    s = b.plan
    if k - 4 in b.loop.starts and not b.obstacle:
        blobs = walls(b.image())
        if blobs and blobs[0][-1] > 220:
            b.obstacle = True
            a = s[k - 1]
            b.drive((*a[:2], a[2] + 140, *a[3:]), 15)
            raise_by(s, [k], 140)
    if (k - 4 in b.loop.starts or k - 5 in b.loop.starts) and (b.retries or b.obstacle):
        n = b.cap - b.t
        end = next((j for j in range(k, len(s)) if s[j][3] < 0), len(s) - 1)
        if end >= len(s) - 2 and sum(a[-1] for a in s[k:end]) + 6 > n:
            seq = b.loop.reserve(s[k:end] + [(*s[end][:-1], 7)])
            s[k : end + 1] = seq


def refit(b, k, d):
    if not d:
        return
    delta = np.array(d, dtype=float)
    if k == 1:
        if abs(delta[0]) > 120:
            delta = np.array([np.sign(delta[0]) * 75, delta[1]])
        elif abs(delta[0]) > abs(delta[1]):
            delta *= 1.1
    elif k == 4:
        if np.linalg.norm(delta) < 32:
            return
        if b.loop.bad_descent:
            return
        delta *= (
            1.24
            if delta[0] < 0 and np.linalg.norm(delta) < 85
            else 0.7
            if delta[0] < 0
            else 1
        )
    return tuple(np.rint(delta).astype(int))


def verify(b, k):
    if (
        k - 2 in b.loop.starts
        and 0.077 < b.width() < 0.079
        and not b.retries
        and b.cap - b.t > 120
    ):
        a = b.plan[k]
        for j in range(32):
            if b.stop or b.width() < 0.069:
                break
            b.drive(a, 1)


def follow(b, k):
    for h, x, y, r, g, l in anchors(b.i):
        if h != k - 1 or b.obstacle:
            continue
        score, u, v = drift(b.first, b.image(), x, y, min(r, 12))
        if score < 0.73 or not 13 < np.hypot(u, v) < 31:
            continue
        dx, dy = project(x, g, l, u, v, 0.7)
        if len(b.loop.starts) > 1 and score >= 0.84:
            dx, dy = project(x, g, l, u, v, 1.0)
        shift(b.plan, k, k + 3, dx, dy)
        a = b.plan[k]
        if len(b.loop.starts) > 1:
            # Follow only after withdrawing vertically from the original footprint.
            # Allocate the previous 18 extra ticks across clearance and travel.
            x0, y0, z0 = b.read("pos")
            top = a[2] + 132
            n = min(10, max(1, int(np.ceil((top - z0) / 11))))
            b.drive((x0, y0, top, *a[3:]), n)
            b.drive((*a[:2], top, *a[3:]), 18 - n)

            b.events.append(["clear", k, n])
        else:
            b.drive((*a[:2], a[2] + 132, *a[3:]), 10)
            b.drive(a, 8)


LIMIT, SOFT, SPAN = 11.8, 0.4, 25


class Innovation:
    def __init__(self):
        self.prev = None
        self.cmd = np.zeros(3)
        self.timeout = 0
        self.count = 0

    def update(self, b, p, a, u):
        if self.prev is not None:
            v = p - self.prev
            residual = np.linalg.norm(v - self.cmd * 12.5)
            self.count = self.count + 1 if residual > LIMIT else 0
            if self.count >= 2 and self.timeout <= 0:
                b.events.append(["brake", b.t, round(residual, 1)])
                self.timeout = SPAN if len(a) > 5 else 14
                self.gain = SOFT if len(a) > 5 else 0.55
            if self.timeout > 0:
                self.timeout -= 1
                delta = np.array(a[:3]) - p
                u[:3] = np.clip((delta) * 0.025, -0.8, 0.8) * self.gain
                u[3:6] *= self.gain
        self.cmd = u[:3].copy()
        self.prev = p.copy()


def offset(b, k, x, y, z):
    for j in range(k, min(k + 3, len(b.plan))):
        a = b.plan[j]
        b.plan[j] = (a[0] + x, a[1] + y, a[2] + (z if j > k else 0), *a[3:])


def place(b, k):
    if k - 4 not in b.loop.starts or b.width() < 0.002:
        return
    s = b.plan
    if b.obstacle:
        if "detour" in b.events and len(s) == 8:
            v = np.subtract(s[k][:2], s[k - 4][:2])
            dist = np.linalg.norm(v)
            if b.tall_wall and v[1] < -45:
                q = s[k]
                s[k] = (*q[:-1], min(34, q[-1]))
                offset(b, k, -22, 22, 110)
                return
            if dist > 220 or dist < 40:
                return
            q = s[k]
            s[k] = (*q[:-1], 27)
        return
    if len(b.loop.starts) > 1 and k - 4 == b.loop.starts[-1]:
        if 0.012 < b.width() < 0.062:
            offset(b, k, 12, -15, 16)


def interior(b, k):
    if k - 4 not in b.loop.starts or b.obstacle or b.width() < 0.002:
        return
    for h, x, y, r, g, l in anchors(b.i):
        if h != k:
            continue
        src = b.first[y - 22 : y - 2, x - 10 : x + 10]
        if (src.max(2) < 55).mean() < 0.8:
            continue
        patch = b.image()[y - 22 : y - 2, x - 10 : x + 10]
        if (patch.min(2) > 58).mean() > 0.18:
            b.events.append(["occupied", k])
            offset(b, k, -8, -28, 54)
            if b.axis:
                offset(b, k, -10, -8, -70)


CLOSE, RATE, ROT = 5, 0.55, 0.215


def sync(b, k):
    if not getattr(b, "lag", 0):
        return
    if k - 2 in b.loop.starts and len(b.plan) > 9:
        a = b.plan[k]
        b.plan[k] = (*a[:-1], a[-1] + CLOSE)
        j = k + 2
        if j < len(b.plan):
            a = b.plan[j]
            b.plan[j] = (*a[:-1], max(15, a[-1] - CLOSE // 2))


EXTRA, TAKE, DECAY = 7, 1, 0


class Feedback:
    def __init__(self, i, pos):
        nominal = describe(i).home
        offset = np.array([120.0, -90.0, 75.0])
        self.bias = (
            offset if np.linalg.norm(pos - nominal - offset) < 45 else np.zeros(3)
        )
        self.queue = []
        self.delay = 0
        self.seen = []

    def estimate(self, x):
        p = x * 1000
        if not self.delay and 5 < len(self.seen) < 16:
            for j, prev in enumerate(self.seen[:-3]):
                if (
                    np.linalg.norm(prev - p) < 0.001
                    and np.linalg.norm(p - self.seen[-1]) > 8
                ):
                    self.delay = 2 * (len(self.seen) - j)
                    break
        if len(self.seen) < 16:
            self.seen.append(p.copy())
        pred = 0
        if self.delay:
            q = self.queue[-self.delay :]
            if len(q) < self.delay:
                q = q[len(q) - self.delay // 2 : self.delay // 2] + q
            pred = np.sum(q, axis=0) * 12.5
        return (p - self.bias + pred) / 1000

    def update(self, act):
        if self.delay:
            act[3:6] *= ROT
        self.queue.append(act[:3].copy())
        if len(self.queue) > 20:
            self.queue.pop(0)


class Watch:
    def __init__(self):
        self.last = None
        self.frozen = 0
        self.cool = 0

    def update(self, b, p, a, act):
        if self.last is not None:
            dp = p - self.last
            self.frozen = (
                self.frozen + 1
                if np.linalg.norm(dp) < 0.0001 and np.linalg.norm(act[:3]) > 0.25
                else 0
            )
            if self.frozen >= 2 and np.linalg.norm(p - a[:3]) < 75:
                act[:6] = 0
            if np.linalg.norm(dp) > 22 and self.frozen < 2 and b.t < 70:
                self.cool = 38
            if self.cool:
                act[:3] *= 0.52
                act[3:6] *= 0.3
                self.cool -= 1
        self.last = p.copy()
