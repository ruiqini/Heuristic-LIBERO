"""Pre-grasp feasibility and contact planning in the calibrated table frame (mm)."""

import cv2, numpy as np
from dataclasses import dataclass
from vision import walls
from contact import package


@dataclass
class Pick:
    center: tuple
    span: float
    clearance: float
    wall: tuple = ()

    @property
    def route(self):
        if self.span > 80:
            return "overhang"
        if self.clearance < 0:
            return "slide"
        return "direct"


def measure(b):
    # Estimate projected jaw span and swept palm clearance before descent.
    if b.spec.part == "spine":
        im = b.read(True)
        b.views += 1
        opts = []
        for c in cv2.findContours(
            (im.max(2) < 108).astype("uint8"),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )[0]:
            (u, v), (w, h), angle = cv2.minAreaRect(c)
            if not (
                20 < min(w, h) < 29
                and 34 < max(w, h) < 46
                and 20 < u < 139
                and 32 < v < 134
                and cv2.contourArea(c) > 0.82 * w * h
            ):
                continue
            crop = im[int(v) - 5 : int(v) + 5, int(u) - 5 : int(u) + 5].astype(float)
            if crop[:, :, 2].mean() <= crop[:, :, 1].mean() + 2:
                continue
            center = np.rint(b.read("pos")[:2] + np.array([92.4 - v, 79.4 - u]) * 3.8)
            opts.append(Pick(tuple(center), min(w, h) * 3.8, 0))
        if len(opts) == 1:
            return opts[0]
    if b.spec.receiver != "bowl":
        return
    regions = walls(b.first)
    uv = package(b.first)
    if not regions or uv is None:
        return
    a, c, l, h, n = regions[0]
    u, v = uv
    if not (a + l < u + 2 and c < v < c + h + 16 and h >= 38 and n >= 160):
        return
    center = (
        round(-60 + 4.6 * (v - 157.5)),
        round(118 + 3.25 * (u - 165.5 - 0.20 * (v - 157.5))),
    )
    return Pick(center, 42.0, (u - a - l) * 3.25 - 117, (a, c, l, h))


def run(b, k):
    p = getattr(b, "proposal", None)
    if p is None or p.route == "direct" or b.stop:
        return False
    b.events.append([p.route, round(p.span, 1), round(p.clearance, 1)])
    b.quick = True
    if p.route == "overhang":
        return overhang(b, p)
    return slide(b, p)


def slide(b, p):
    x, y = p.center
    a, c, l, h = p.wall
    thin = h > l * 2
    b.quick = True

    def go(x, y, z, g, t, roll=0):
        if not b.stop:
            b.drive(
                (x, y, z, g, *roll, t)
                if isinstance(roll, tuple)
                else (x, y, z, g, roll, 0, t),
                t,
            )

    # Align the long palm axis with a narrow partition and cant away
    # from it. The other orientation fits beside a broad pedestal.
    tilt = (0, 1.56, 0.64) if thin else 0.45
    approach = 66 if thin else 110
    yoff = 5 if thin else 9
    plane = 907 if thin else 913
    go(x - approach, y + yoff, 1130, 1, 17, tilt)
    go(x - approach, y + yoff, plane, 1, 23, tilt)
    go(x + 111, y + yoff, plane, 1, 30, tilt)
    go(x + 103, y + yoff, 1090, 1, 17, tilt)
    go(x + 165, y, 1090, -1, 14)
    pos = post_push(b.image())
    px, py, yaw = pos if pos else (x + 173, y, 0.0)
    b.events.append(["pick", px, py, round(yaw, 2)])
    go(px, py, 908, -1, 25, (0, yaw, 0))
    go(px, py, 908, 1, 14, (0, yaw, 0))
    go(px, py, 1220, 1, 30, (0, yaw, 0))
    tx, ty = (
        (-112, 0)
        if thin
        else (-95 + round((c + h * 0.5 - 141) * 4.5), round((a + l * 0.5 - 128) * 2.9))
    )
    go(tx, ty, 1220, 1, 33)
    height = 1065 if thin else 1085
    go(tx, ty, height, 1, 21)
    go(tx, ty, height, -1, 16)
    go(tx, ty, 1220, -1, 20)
    return True


def post_push(im):
    r, g, b = im.astype("int16").transpose(2, 0, 1)
    mask = ((b > r + 14) & (b > g + 8) & (b > 50)).astype("uint8")
    mask[:166] = 0
    mask[:, :138] = 0
    choices = []
    for c in cv2.findContours(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), "uint8")),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )[0]:
        (u, v), (w, h), a = cv2.minAreaRect(c)
        if 10 < min(w, h) < 21 and 20 < max(w, h) < 34 and cv2.contourArea(c) > 170:
            yaw = np.deg2rad(-a if h > w else 90 - a)
            choices.append(
                (
                    round(130 + 3.55 * (v - 206)),
                    round(148 + 2.73 * (u - 183) - 0.65 * (v - 206)),
                    yaw,
                )
            )
    if len(choices) == 1:
        return choices[0]


def overhang(b, p):
    # A broad flat object cannot pass between the open fingers.
    # Use the edge of the work surface to expose the thickness instead.
    x, y = p.center

    def to(x, y, z, g, n, roll=0, yaw=0):
        if not b.stop:
            b.drive((x, y, z, g, roll, yaw, n), n)

    # Push the book away from the fixtures to clear a straight lane.
    to(x, y - 95, 992, 1, 21)
    to(x, y - 95, 902, 1, 14)
    to(x, 415, 902, 1, 40)
    to(x, 415, 1040, 1, 14)
    # Use the two open fingers as a fence.
    to(-80, 480, 1020, -1, 20)
    to(-80, 480, 903, -1, 16)
    to(-608, 480, 903, -1, 54)
    to(-608, 480, 903, -1, 8)
    to(-608, 480, 1090, -1, 17)
    # Confirm that the leading edge is visible near the drop-off.
    wrist = b.read(True)
    b.views += 1
    patch = wrist[85:131, 36:123].astype("int16")
    hits = (
        (patch[:, :, 2] > patch[:, :, 1] + 2)
        & (patch.max(2) < 112)
        & (patch.min(2) > 24)
    ).sum()
    b.events.append(["ledge", int(hits)])
    if hits < 70:
        return True
    to(-755, 425, 1090, -1, 50, 1.57, 1.57)
    to(-755, 425, 902, -1, 20, 1.57, 1.57)
    to(-708, 425, 902, -1, 15, 1.57, 1.57)
    to(-708, 425, 902, 1, 14, 1.57, 1.57)
    to(-721, 425, 1125, 1, 26, 1.57, 1.57)
    b.events.append(["held", round(b.width() * 1000, 1)])
    if 0.018 < b.width() < 0.05:
        to(-480, 351, 1230, 1, 32, 0.70, 1.57)
        to(-398, 215, 1230, 1, 24, 0, 1.57)
        for z, g, n in [(1200, 1, 38), (1090, 1, 28), (1090, -1, 18), (1200, -1, 18)]:
            b.drive((-438, -143, z, g, 0, 1.57, 0.78, n), n)
    return True
