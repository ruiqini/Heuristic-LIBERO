LEVEL = 4
from sense import acquire
from servo import shift
import numpy as np
import geometry
import contact


def before(b, k, phase):
    if LEVEL < 3:
        return False
    if phase == "transport" and LEVEL >= 4 and contact.lid(b, k):
        return True
    if phase == "descend" and LEVEL >= 4:
        contact.stage(b, k)
    if phase == "transport" and b.spec.receiver not in ("drawer", "bowl"):
        geometry.free_slot(b, k)
    if (
        phase == "close"
        and b.read("pos")[2] - b.plan[k][2] > 90
        and not b.retries
        and b.cap - b.t > 140
    ):
        b.events.append(["blocked", k])
        s = b.plan
        h = k - 2
        b.drive(s[h], 25)
        if b.stop:
            return True
        m = acquire(b, h, True)
        if not b.stop:
            geometry.grasp(b, h, m, True)
        b.retries += 1
        b.drive(s[h + 1], 37)
        if b.read("pos")[2] - s[k][2] > 85:
            return True
    return False


def after(b, k, phase):
    if LEVEL < 2:
        return False
    if phase == "approach":
        # Do not move for a second view near a wall or with limited
        # travel time. Retain parallax for thin edges and ambiguous grasps.
        if b.spec.part != "spine":
            if (
                b.spec.part == "rim"
                or not b.loop.transfers.standalone
                or b.obstacle
                or 0 in b.moved
            ):
                return False
            if b.spec.receiver == "basket" and b.spec.radius >= 40:
                return False
        if getattr(b, "proposal", None) and b.proposal.route != "direct":
            return False
        b.obs = acquire(b, k)
        if b.obs is not None:
            delta = np.rint(b.obs[0] - b.plan[k + 1][:2]).astype(int)
            if np.linalg.norm(delta) > 11:
                shift(b.plan, k + 1, k + 4, *map(int, delta))
            if LEVEL >= 3:
                geometry.grasp(b, k, b.obs)
    elif phase == "lift" and not b.holding and not b.retries and b.cap - b.t > 167:
        s = b.plan
        o = acquire(b, k - 3, True)
        if o is None:
            return False
        if LEVEL >= 3:
            geometry.grasp(b, k - 3, o)
        xy = o[0]
        b.retries += 1
        for j, n in [(k - 3, 15), (k - 2, 32), (k - 1, 14), (k, 31)]:
            if b.stop:
                break
            b.drive((*xy, *s[j][2:]), n)
        b.holding = b.width() > 0.003
        b.lost = not b.holding
        s[k + 1 :] = b.loop.reserve(s[k + 1 :])
        return True
    return False
