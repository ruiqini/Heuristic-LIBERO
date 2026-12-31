import numpy as np


def sense(b, k):
    if "wrist_uncertain" not in b.events or k - 2 not in b.loop.starts or b.retries:
        return
    p = b.plan[k]
    # A fully spread gripper after commanding closure indicates delayed execution.
    if b.width() > 0.079 and not b.stop:
        for j in range(18):
            if b.stop or b.width() < 0.058:
                break
            b.drive(p, 1)


def cautious(b, a, pos, act):
    if "wrist_uncertain" not in b.events or a[3] > 0 or b.holding or b.retries:
        return
    x, y, z = np.array(a[:3]) - pos * 1000
    if -160 < z < 0 and np.hypot(x, y) < 22:
        act[2] = max(-0.4, act[2])
