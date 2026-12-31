"""Bounded online tracking, grasp evidence and recovery for pick/lift sequences."""

import cv2
import numpy as np
from vision import anchors, project
from servo import shift
from recovery import compress


def displacement(a, b, x, y, r):
    # A pair of overlapping local descriptors must agree on the same target.
    left = max(0, x - 62)
    top = max(0, y - 56)
    view = b[top : y + 56, left : x + 62]
    hits = []
    for radius in (r, max(6, r - 4)):
        patch = a[y - radius : y + radius, x - radius : x + radius]
        if patch.size == 0 or np.std(patch) < 9:
            return
        z = cv2.matchTemplate(view, patch, cv2.TM_CCOEFF_NORMED)
        _, s, _, (u, v) = cv2.minMaxLoc(z)
        if s < 0.65:
            return
        z[max(0, v - 6) : v + 7, max(0, u - 6) : u + 7] = -1
        if z.max() > s - 0.04:
            return
        hits.append((u + radius + left - x, v + radius + top - y))
    if np.linalg.norm(np.subtract(*hits)) > 3:
        return
    return hits[0]


class Monitor:
    def __init__(self, b):
        self.b = b
        self.positions = []
        self.state = "free"
        self.h = None
        self.widths = []
        self.origin = {}
        for h in b.loop.starts:
            self.origin[h] = np.array(b.plan[h + 1][:2])

    def phase(self, k):
        b = self.b
        if b.loop.transfers.phase(k) == "close":
            self.h = k - 2
            self.state = "closing"
            self.widths = []

    def sample(self, a):
        self.positions.append(self.b.read("pos")[2])
        if self.h is None:
            return
        if a[3] < 0:
            self.h = None
            self.state = "free"
            return
        w = self.b.width() * 1000
        self.widths.append(w)
        if len(self.widths) < 4:
            return
        if max(self.widths[-3:]) < 2.9:
            self.state = "lost" if self.state in ("held", "lost") else "empty"
        elif 3.5 < w < 74 and np.ptp(self.widths[-4:]) < 2.5:
            self.state = "held"

    def finish(self, k):
        flow = self.b.loop.transfers
        stage = flow.phase(k)
        if stage in ("lift", "transport", "lower"):
            block = flow.by_step[k]
            self.b.events.append(
                [
                    "transfer",
                    block.start,
                    stage,
                    self.state,
                    round(self.b.width() * 1000, 1),
                    self.b.cap - self.b.t,
                ]
            )
        if self.h is not None and k == self.h + 3:
            self.b.events.append(["lift", self.state])

    def target(self, h):
        b = self.b
        points = [a[1:] for a in anchors(b.i) if a[0] == h]
        if not points:
            return
        x, y, r, g, l = points[0]
        off = displacement(b.first, b.image(), x, y, min(13, r + 2))
        if off is None:
            return
        dx, dy = project(x, g, l, *off)
        if np.hypot(dx, dy) > 195:
            return
        return self.origin[h] + [dx, dy]

    def rescue(self, k):
        b = self.b
        s = b.plan
        flow = b.loop.transfers
        if flow.phase(k) != "lift":
            return False
        block = flow.by_step[k]
        h = block.start
        if self.h != h:
            return False
        gate = block.retry_gate(b, self.state)
        if gate != "no_loss_evidence":
            b.events.append(["retry_gate", h, gate])
        if gate != "locate":
            return False
        target = self.target(h)
        if target is None:
            return False
        delta = target - s[h + 1][:2]
        if np.linalg.norm(delta) < 45:
            return False
        if np.linalg.norm(delta) > 198:
            return False
        b.events.append(["reacquire", self.state, *map(int, delta)])
        b.retries += 1
        shift(s, h, k + 1, *map(int, delta))
        a = s[h + 1]
        up = min(s[h][2], a[2] + 110)
        # Open above the target, settle, close and lift before resuming transport.
        b.drive((*a[:2], up, *a[3:]), 12)
        b.drive(a, 21)
        self.phase(h + 2)
        b.drive(s[h + 2], 13)
        b.drive(s[k], 20)
        b.holding = self.state == "held"
        b.lost = not b.holding
        b.events.append(["retry_lift", self.state])
        s[k + 1 :] = compress(s[k + 1 :], b.cap - b.t)
        return True
