import cv2, numpy as np
from pathlib import Path
from vision import anchors, walls, project
from skills import drift
from servo import shift


def compress(plan, left):
    total = sum(a[-1] for a in plan)
    if total <= left or not plan:
        return list(plan)
    floor = np.array([min(8 if a[3] > 0 else 6, a[-1]) for a in plan])
    slack = np.array([a[-1] for a in plan]) - floor
    if not slack.sum():
        return list(plan)
    frac = max(0, (left - floor.sum()) / slack.sum())
    ticks = floor + np.diff(np.rint(np.r_[0, slack.cumsum()] * frac).astype(int))
    return [(*a[:-1], int(n)) for a, n in zip(plan, ticks)]


class Loop:
    def __init__(self, bot):
        self.b = bot
        s = bot.plan
        from transfer import Transfers

        self.transfers = Transfers(s)
        self.starts = self.transfers.starts
        self.bad_descent = False

    def observe(self, k):
        b = self.b
        if (
            k - 1 in self.starts
            and round(float(np.linalg.norm(b.read("pos") - b.plan[k][:3])), 1) > 26
        ):
            self.bad_descent = True

    def reserve(self, seq):
        return compress(seq, self.b.cap - self.b.t)
