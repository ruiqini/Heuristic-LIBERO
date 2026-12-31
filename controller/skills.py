import numpy as np


def action(p, q, step):
    x, y, z, g = step[:4]
    if len(step) == 6:
        a = step[4] * 0.5
        q = np.array(
            [
                q[0] * np.cos(a) + q[3] * np.sin(a),
                q[1],
                q[2],
                q[3] * np.cos(a) - q[0] * np.sin(a),
            ]
        )
    return np.r_[
        np.clip((np.array([x, y, z]) * 0.001 - p) * 25, -0.8, 0.8),
        np.clip(np.array([q[3], q[2], -q[1]]) * 5 * np.sign(q[0]), -0.4, 0.4),
        g,
    ]


import cv2, base64
from scipy.spatial.transform import Rotation as R


def control(p, q, a):
    if len(a) < 7:
        return action(p, q, a)
    rot = R.from_euler("xyz", [np.pi - a[4], 0, a[5]])
    if len(a) == 8:
        rot = R.from_rotvec([-a[6], 0, 0]) * rot
    v = (rot * R.from_quat(q).inv()).as_rotvec()
    return np.r_[
        np.clip((np.array(a[:3]) * 0.001 - p) * 25, -0.8, 0.8),
        np.clip(5 * v, -0.45, 0.45),
        a[3],
    ]


def locate(im, t):
    x, y, W, data = t
    b = np.frombuffer(base64.b85decode(data), np.uint8)
    k = np.column_stack((b // 16, b % 16)).reshape(12, 12)
    a = cv2.matchTemplate(im[y - 19 : y + 19, x - 19 : x + 19], k, cv2.TM_CCOEFF_NORMED)
    u, v = cv2.minMaxLoc(a)[3]
    if 0 < u < 26 and 0 < v < 26:
        s = a[v, u]
        du = (
            0.5
            * (a[v, u + 1] - a[v, u - 1])
            / max(1e-6, 2 * s - a[v, u - 1] - a[v, u + 1])
        )
        dv = (
            0.5
            * (a[v + 1, u] - a[v - 1, u])
            / max(1e-6, 2 * s - a[v - 1, u] - a[v + 1, u])
        )
        u += du
        v += dv
    return tuple(map(round, [u - 13, v - 13, 1] @ np.array(W)))


# A point is (index of the visual anchor, dx, dy), or an absolute nominal
# table point (None, x, y). All points are refined online by the same executor.
from dataclasses import dataclass


@dataclass(frozen=True)
class Move:
    source: tuple
    destination: tuple
    levels: tuple
    yaw: float = None
    ticks: tuple = (26, 34, 14, 36, 52, 24, 14, 18)


def opening(x, y):
    u = x + 2
    v = y + 102
    z = 1089
    r = 1.38
    return [
        (u, 60, 1170, -1, r, 35),
        (u, 20, z, -1, r, 21),
        (u, v - 4, z, -1, r, 23),
        (u, v - 4, z, 1, r, 12),
        (u, v + 129, z, 1, r, 22),
        (u, 15, 1090, -1, r, 9),
        (-140, 50, 1190, -1, 29),
    ]


def activate(x, y):
    return [
        (x - 4, y, z, g, 0, a, t)
        for z, g, a, t in [
            (1090, -1, 0, 31),
            (945, -1, 0, 28),
            (945, 1, 0, 12),
            (945, 1, 1.52, 22),
            (945, -1, 1.52, 12),
            (1140, -1, 1.52, 26),
        ]
    ]


DUAL = (998, 1040, 1160)
CARRY = (31, 27, 12, 26, 43, 22, 13, 18)
RECIPES = {
    1: [Move((None, 50, -100), (None, 0, 260), (12, 158, 245))],
    8: [Move((None, -120, -240), (None, 0, 260), (14, 158, 245))],
    10: [Move((None, -60, 157), (None, 60, 157), (927, 950, 1110))],
    18: [Move((None, 5, 257), (None, 60, 157), (927, 950, 1110))],
    23: [
        (opening, 1),
        Move(
            (0, -31, 29),
            (1, -9, 176),
            (929, 1130, 1260),
            None,
            (0, 35, 13, 36, 30, 18, 14, 0),
        ),
    ],
    26: [Move((None, -50, 130), (None, -90, 0), (911, 980, 1120))],
    35: [Move((0, 0, 0), (None, -425, -145), (982, 1120, 1210))],
    38: [
        (activate, -1),
        Move((1, 0, 5), (-1, 150, -45), DUAL, 1.57, CARRY),
        Move((0, 0, 0), (-1, 150, 45), DUAL, 1.57, CARRY),
    ],
}


def program(i, im, locate=locate):
    anchors = [locate(im, t) for t in T.get(i, ())]

    def position(q):
        j, x, y = q
        return (x, y) if j is None else (anchors[j][0] + x, anchors[j][1] + y)

    work = []
    for op in RECIPES[i]:
        if not isinstance(op, Move):
            primitive, index = op
            work.extend(primitive(*anchors[index]))
            continue
        z, w, h = op.levels
        src = position(op.source)
        dst = position(op.destination)
        rot = () if op.yaw is None else (0, op.yaw)
        for j, (height, grip, n) in enumerate(
            zip((h, z, z, h, h, w, w, h), (-1, -1, 1, 1, 1, 1, -1, -1), op.ticks)
        ):
            if n:
                work.append((*(src if j < 4 else dst), height, grip, *rot, n))
    return work


T = {
    23: [
        (
            128,
            137,
            [[0.111, 3.374], [5.182, -0.042], [-90.755, 2.217]],
            b"?)=Pr+_;I&tZ4m~o2-e2YKVuHnYLw!cV$+LM`m|tbcJ$7Mnpv>0#+n-G&4~YM`LP-nPZ5Rn4GqWnrxWM&XI|^oXod~",
        ),
        (
            66,
            163,
            [[0.002, 2.705], [3.783, 0.661], [31.348, -238.312]],
            b"000310000000000000000TBQI004@r000mGzyAOL006D-000mGHB|rr000005C8xG000mG000005C8xG001BW00000",
        ),
    ],
    35: [
        (
            175,
            184,
            [[-0.174, 2.564], [3.933, -0.469], [-200.111, 142.667]],
            b"000000BisN000BbKmY&$3C;8X003>>_y7O{-OPXh013>@0001N%*+4)1I*0KVE_rt%*@?mY|PBe-QC^X%*@^0-QC^Y",
        )
    ],
    38: [
        (
            208,
            130,
            [[0.013, 2.941], [4.57, -0.953], [-49.585, 245.987]],
            b"@Bjb%A|n6)|LzeY|NrjoFaYoF?%Mzp?(Xi}5C_ig?%lV0-tO-1-QDj0?(XjH@Bjb*?(XmZ|NsB)@Bjb*|No!w|NsC0",
        ),
        (
            147,
            141,
            [[0.001, 2.685], [4.017, -0.19], [47.613, 52.716]],
            b"ySux)ySux)ySux)ySux)ySux)ySux)ySux)ySux)ySux)ySux)ySux)ySux)ySu!*ySuy2|L)tn@BjA%f9?POKmZ5-",
        ),
        (
            80,
            131,
            [[0.05, 3.665], [5.135, 0.614], [-201.242, -197.996]],
            b"5fKp)5swiO5fKqj5fKp)5f2d}ArTP|cXwBJLJu=DGczF%Gcz+X5Kl8RLm>daG(<rF2mfX<5deSx5fKpx|NsC0|NsC0",
        ),
    ],
}


def flow(a, b, x, y, r=12):
    t = a[y - r : y + r, x - r : x + r]
    z = cv2.matchTemplate(
        b[max(0, y - r - 17) : y + r + 17, max(0, x - r - 17) : x + r + 17],
        t,
        cv2.TM_CCOEFF_NORMED,
    )
    _, s, _, (u, v) = cv2.minMaxLoc(z)

    def f(a, i):
        return (
            i
            - 17
            + 0.5 * (a[i + 1] - a[i - 1]) / max(1e-5, 2 * s - a[i - 1] - a[i + 1])
        )

    if min(u, v, 34 - u, 34 - v) < 1 or s < 0.55:
        return 0, 0
    return f(z[v], u), f(z[:, u], v)


def adjust(i, k, s, first, now):
    params = {
        (1, 4): (204, 133, 6.6, 3.6, 0.24),
        (8, 4): (204, 133, 6.6, 3.6, 0.24),
        (1, 0): (99, 146, 6.2, 3.5, -0.16),
        (8, 0): (64, 118, 7.8, 3.8, -0.37),
        (38, 14): (208, 130, 4.5, 2.6, 0.33),
    }
    if (i, k) not in params:
        return
    x, y, g, l, c = params[i, k]
    u, v = flow(first, now(), x, y, 12)
    dx, dy = round(v * g), round((u - c * v) * l)
    if abs(dx) < 6:
        dx = 0
    if abs(dy) < 6:
        dy = 0
    if abs(dx) + abs(dy) > 110:
        return
    for j in range(k, k + 4):
        a, b, *p = s[j]
        s[j] = (a + dx, b + dy, *p)
    return dx, dy


def drift(a, b, x, y, r):
    p = a[y - r : y + r, x - r : x + r]
    w = min(28, x - r, 256 - x - r, y - r, 256 - y - r)
    z = cv2.matchTemplate(
        b[y - r - w : y + r + w, x - r - w : x + r + w], p, cv2.TM_CCOEFF_NORMED
    )
    _, s, _, (u, v) = cv2.minMaxLoc(z)
    return round(s, 2), u - w, v - w


import re


# Resolve a skill by object and relation. Reject unsupported instructions.
def task(text):
    s = text.lower().replace("-", " ")

    def has(pattern):
        return re.search(pattern, s)

    if has("book|caddy|pages|printed|tome|reading|bound volume"):
        return 35
    if has("moka|coffee|espresso|brewers"):
        return 38
    if has("drawer|sliding|compartment|top layer|uppermost.*storage"):
        return 23
    if has("pudding|chocolate|cocoa|dessert"):
        return 8
    if has("cheese|bagel|spread|dairy"):
        return 26 if has("bowl|basin|mixing|vessel|round.*container|dish") else 1
    if has("between|sandwich|flank|amid|separat|middle of the plate"):
        return 10
    if has("bowl|basin|plate|dish"):
        return 18
    raise ValueError("Unsupported instruction", text)


def late(i, k, a, b):
    if k == 1:
        params = {
            1: (98, 155, 16, 6, 3.5, -0.16),
            8: (64, 135, 13, 7.3, 3.8, -0.37),
            10: (190, 150, 13, 3.6, 2.4, 0.2),
            18: (225, 167, 10, 3.3, 2.4, 0.32),
            26: (174, 164, 16, 3.5, 2.4, 0.14),
            35: (184, 160, 7, 3.6, 2.4, 0.2),
        }
    elif k == 5:
        params = {1: (205, 144, 7, 6.6, 3.6, 0.24), 8: (205, 144, 7, 6.6, 3.6, 0.24)}
    elif k == 4:
        params = {
            10: (198, 181, 13, 3.3, 2.4, 0.22),
            18: (192, 182, 13, 3.3, 2.4, 0.22),
            26: (131, 144, 13, 3.6, 2.5, 0),
            35: (88, 111, 7, 3.8, 2.5, -0.1),
        }
    else:
        return
    if i not in params:
        return
    x, y, r, g, l, c = params[i]
    score, u, v = drift(a, b(), x, y, r)
    if score < (0.49 if i == 8 or k == 5 else 0.59) or abs(u) + abs(v) < 10:
        return
    return round(v * g), round((u - c * v) * l)
