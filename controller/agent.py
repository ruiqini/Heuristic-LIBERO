import staging
import tracker
import footprint
import posture
import surface
import spread
import fusion
import register602, policy, scene
import checks, guards

import observer
import dwell
import receiver
import cv2, numpy as np
from pathlib import Path
import skills as p, servo, control, recovery
from vision import Camera, region, search

bank = np.load(Path(__file__).parent / "prior.npz")


def local(bot, im, t):
    x, y = t[:2]
    a = im[y - 19 : y + 19, x - 19 : x + 19]
    patch = bank[str((bot.i, x, y))]
    T = patch[9:29, 9:29]
    z = cv2.matchTemplate(a, T, cv2.TM_CCOEFF_NORMED)
    _, s, _, (u, v) = cv2.minMaxLoc(z)
    if not bot.reg.weak and (
        (s > 0.74 and np.hypot(u - 9, v - 9) > 5) or (s > 0.91 and z[9, 9] > 0.90)
    ):
        return p.locate(im, t)
    j = im.copy()
    j[y - 19 : y + 19, x - 19 : x + 19] = patch
    bot.anchor_scores.append(round(s, 2))
    return p.locate(j, t)


def plan(bot):
    plan = p.program(bot.i, bot.im, lambda im, t: local(bot, im, t))
    if not bot.reg.weak and sum(s < 0.7 for s in bot.anchor_scores) > 1:
        return p.program(bot.i, bot.im)
    return plan


class Agent:
    def __init__(self, i, read, step):
        self.i = i
        self.spec = scene.describe(i)
        self.read = read
        self.step = step
        self.anchor_scores = []
        self.lag = 0
        self.t = 0
        self.retries = 0
        self.views = 0
        self.events = []
        self.cap = [280, 220, 300, 520][i // 10]
        rgb = read()
        self.raw_scene = rgb
        self.reg = Camera(i, rgb)
        register602.register(self.reg, i, rgb)
        if self.spec.shared:
            from vision import recalibrate

            recalibrate(self.reg, rgb)
        self.first = self.reg.warp(rgb)
        self.im = self.gray(self.first)
        self.plan = plan(self)
        servo.observe(self)
        self.ok = 0
        self.stop = False
        self.axis = False

        self.cached = -1
        self.loop = recovery.Loop(self)
        self.anchor = self.loop.starts[0]
        import relative

        relative.align(self)
        control.setup(self)
        servo.locate(self)
        servo.setup(self)
        servo.grip(self)
        fusion.side(self)
        self.monitor = observer.Monitor(self)

    @staticmethod
    def gray(rgb):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    def image(self):
        if self.cached != self.t:
            self.cached = self.t
            self.views += 1
            self.frame = self.reg.warp(self.read())
        return self.frame

    def width(self):
        return self.read("width")

    def drive(self, a, n, phase=None):
        for _ in range(n):
            if self.stop:
                return
            self.ok = int(self.step(a))
            self.t += 1
            self.stop = bool(self.ok or self.t >= self.cap)
            self.monitor.sample(a)
            if (
                phase in ("transport", "pretransport")
                and self.holding
                and not self.retries
                and self.width() < 0.0019
            ):
                self.lost = True
                return
        if self.stop or phase in (None, "pretransport") or self.retries:
            return
        for _ in range(1 if phase == "close" else 5):
            if self.stop:
                break
            if phase == "release":
                if self.width() > 0.055:
                    break
            elif phase == "close":
                if self.width() < 0.066:
                    break
            elif np.linalg.norm(self.read("pos") - np.array(a[:3])) < 14:
                break
            self.drive(a, 1)

    def relocalize(self):
        box = region(self.i)
        if not box:
            return
        candidate = search(self.first, self.image(), box, True)
        if candidate is None and self.cap - self.t > 145:
            x, y, z = self.plan[self.anchor][:3]
            self.drive((x - 75, y, z + 30, -1, 9), 9)
            if not self.stop:
                candidate = search(self.first, self.image(), box, True)
        return candidate

    def recover(self, k):
        base = self.anchor
        i = self.i
        left = self.cap - self.t
        if self.retries or left < 87:
            return False
        if not self.loop.transfers.standalone:
            return False
        candidate = self.relocalize()

        if candidate is None and not self.lost:
            return False
        dx, dy, score = candidate or (0, 0, 0)
        if abs(dx) + abs(dy) < 9:
            dx = dy = 0
        seq = self.plan
        x, y = self.origin
        x += dx
        y += dy
        if self.spec.part == "rim" and not (dx or dy):
            y -= 6
        self.retries += 1
        fast = self.cap - self.t < 142
        budget = [10, 22, 11, 18] if fast else [14, 28, 13, 27]
        for j, n in enumerate(budget):
            a = seq[base + j]
            self.drive((x, y, *a[2:]), n)
            if self.stop:
                break
        if fast:
            for j, n in enumerate([31, 17, 8, 9], base + 4):
                if j < len(seq):
                    seq[j] = (*seq[j][:-1], n)
        self.lost = False
        seq[k + 1 :] = self.loop.reserve(seq[k + 1 :])
        self.events.append("regripped" if self.width() > 0.003 else "empty_after_retry")
        return True

    def refine(self, k):
        if self.axis or self.obstacle or self.reg.weak:
            return 0
        s = self.plan
        p.adjust(self.i, k, s, self.im, lambda: self.gray(self.image()))
        if (
            k == 1
            and ("aligned" in self.events or 0 in self.moved)
            or k >= 4
            and 4 in self.moved
        ):
            return 0
        d = p.late(self.i, k, self.first, self.image)
        d = receiver.track(self, k, control.refit(self, k, d))
        if not d:
            return 0
        servo.shift(s, k, 4 if k == 1 else 8, *d)
        if k == 1:
            self.drive((*s[k][:2], *s[0][2:-1], 12), 16)
            return 18
        return 16 if k == 5 else 0

    def execute(self):
        surface.fit(self)
        s = self.plan
        flow = self.loop.transfers
        self.origin = s[self.anchor][:2]
        self.lost = self.holding = False
        for k in range(len(s)):
            if self.stop:
                break
            phase = flow.phase(k)
            if phase == "descend" and staging.run(self, k):
                break
            if fusion.adapt(self, k, phase):
                break
            posture.corridor(self, k, phase)
            surface.alternate(self, k, phase)
            if k < self.anchor - 1 and hasattr(self, "factor"):
                continue
            if not surface.layout(self, k, phase):
                spread.arrange(self, k, phase)
            if not hasattr(self, "factor"):
                spread.grasp(self, k, phase)
            if phase == "transport" and flow.standalone:
                servo.clearance(self)
            servo.check(self, k)
            control.place(self, k)
            surface.clear_slot(self, k, phase)
            footprint.refine(self, k, phase)
            tracker.update(self, k, phase)
            control.sync(self, k)
            control.before(self, k)
            if self.stop:
                break
            guards.fixture(self, k, phase)
            if phase == "close":
                guards.align(self, k)
            if surface.contact(self, k, phase):
                continue
            if self.stop:
                break
            self.monitor.phase(k)
            if policy.before(self, k, phase):
                continue
            if self.stop:
                break
            a = s[k]
            h = 19 if k == 1 else 7 if k == 5 else 30 if k == 4 and a[2] > 600 else 18
            if phase == "descend" and k > 1:
                h = 14
            if phase == "lower" and k > 5:
                h = 10
            n = a[-1]
            if phase == "approach" and k > self.anchor and hasattr(self, "factor"):
                for _ in range(n + 5):
                    if self.stop or a[1] - self.read("pos")[1] <= 165:
                        break
                    self.drive(a, 1)
                continue
            if n > h:
                if phase == "lift" and self.spec.part == "knob" and not self.retries:
                    self.drive(a, 6)
                    tracker.sample(self)
                    self.drive(a, 4)
                    tracker.sample(self)
                    if (
                        not self.stop
                        and spread.slipping(self.monitor.widths)
                        and spread.reacquire(self, k, True)
                    ):
                        continue
                    self.drive(a, 3)
                    tracker.sample(self)
                    if spread.reacquire(self, k):
                        continue
                    self.drive(a, h - 13)
                else:
                    self.drive(a, h)
                if self.stop:
                    break
                if (
                    phase == "approach"
                    and len(self.loop.starts) > 1
                    and k != self.anchor
                ):
                    self.support_votes.append(spread.occupied(self))
                if phase == "lift" and fusion.stalled(self, k):
                    continue
                if (
                    phase == "lift"
                    and self.spec.part == "spine"
                    and fusion.retry(self, k)
                ):
                    continue
                if self.monitor.rescue(k):
                    continue
                if phase == "lift" and guards.salvage(self, k):
                    continue
                if phase == "lower":
                    fusion.fixture_motion(self, k)
                    if not self.stop:
                        guards.follow_support(self, k)
                if phase == "lower" and not self.stop:
                    footprint.avoid(self, k, phase)
                if phase == "descend":
                    guards.bypass(self, k)
                if phase == "descend" and k > 1:
                    control.follow(self, k)
                if self.stop:
                    break
                control.interior(self, k)
                n += self.refine(k) - h
                checks.receiver(self, k)
            self.drive(s[k], n, phase if flow.standalone else None)
            if self.stop:
                break
            self.loop.observe(k)
            fusion.rescan(self, k)
            control.verify(self, k)
            dwell.sense(self, k)
            if self.stop:
                break
            fusion.reseat(self, k, phase)
            if self.stop:
                break
            self.monitor.finish(k)
            if phase == "approach":
                if flow.standalone:
                    servo.wrist(self)
                    self.proposal = staging.measure(self)
                elif self.spec.part == "rim":
                    servo.drawer(self)
            if phase == "close":
                self.grip = self.width()
            if phase == "lift":
                self.holding = self.width() > 0.003
                self.lost = not self.holding and getattr(self, "grip", 0) > 0.005
            if policy.after(self, k, phase):
                continue
            if phase == "lift" and not self.holding and not self.stop:
                self.recover(k)
        return self.ok, self.t, self.views, self.retries
