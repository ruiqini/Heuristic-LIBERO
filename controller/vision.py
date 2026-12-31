from pathlib import Path
from scene import describe
import numpy as np
import cv2

cv2.setNumThreads(1)
CUPS = {10: (190, 151), 18: (225, 167)}


def region(i):
    if i in CUPS:
        x, y = CUPS[i]
        return (x, y, 4.45 if y < 160 else 4.05, 2.55, (x - 128) * 0.0041)
    return {
        1: (98, 155, 6.15, 3.4, -0.16),
        8: (64, 126, 7.8, 3.7, -0.37),
        26: (174, 164, 4.3, 2.55, 0.14),
        35: (184, 160, 3.7, 2.4, 0.2),
    }.get(i)


def project(x, g, l, u, v, scale=1):
    return round(v * g * scale), round((u - (x - 128) * 0.0048 * v) * l * scale)


class Registration:
    def __init__(self, i, rgb):
        self.matrix = None
        with np.load(Path(__file__).parent / "cal" / f"{i}.npz") as data:
            self.cal = data["p"], data["d"]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        det = cv2.SIFT_create(500, contrastThreshold=0.022)
        kp, d = det.detectAndCompute(gray, None)
        if d is None or len(d) < 12:
            return
        points, desc = self.cal
        matches = cv2.BFMatcher().knnMatch(d.astype(np.uint8), desc, k=2)
        pairs = [
            (kp[m.queryIdx].pt, points[m.trainIdx])
            for m, n in matches
            if m.distance < 0.76 * n.distance
            and kp[m.queryIdx].pt[1] > 80
            and points[m.trainIdx, 1] > 80
        ]
        if len(pairs) < 9:
            return
        a, b = np.array(pairs, np.float32).transpose(1, 0, 2).copy()
        mat, mask = cv2.estimateAffinePartial2D(
            a, b, method=cv2.RANSAC, ransacReprojThreshold=4
        )
        if mat is None or mask.sum() < max(8, 0.46 * len(a)):
            return
        good = mask.ravel() > 0
        if np.linalg.norm(np.ptp(a[good], axis=0)) < 86:
            return
        raw = np.median(np.linalg.norm(a[good] - b[good], axis=1))
        error = np.median(
            np.linalg.norm(a[good] @ mat[:, :2].T + mat[:, 2] - b[good], axis=1)
        )
        if (
            4 < raw < 90
            and error < min(3, 0.45 * raw)
            and 0.64 < np.linalg.norm(mat[0, :2]) < 1.55
        ):
            self.matrix = mat

    def warp(self, rgb):
        if self.matrix is None:
            return rgb
        return cv2.warpAffine(
            rgb, self.matrix, (256, 256), borderMode=cv2.BORDER_REPLICATE
        )


def search(first, now, box, wide=False):
    x, y, g, l, c = box
    r = 11
    template = first[y - r : y + r, x - r : x + r]
    if template.std() < 7:
        return
    w = 35 if wide else 23
    x0 = max(0, x - w - r)
    y0 = max(0, y - w - r)
    src = now[y0 : y + w + r, x0 : x + w + r]
    best = -2
    for angle, scale in (
        [(0, 1), (-20, 1), (20, 1), (0, 0.88), (0, 1.12), (-40, 1), (40, 1)]
        if wide
        else [(0, 1)]
    ):
        tmp = (
            cv2.warpAffine(
                template,
                cv2.getRotationMatrix2D((r, r), angle, scale),
                (2 * r, 2 * r),
                borderMode=cv2.BORDER_REPLICATE,
            )
            if angle or scale != 1
            else template
        )
        z = cv2.matchTemplate(src, tmp, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(z)
        du, dv = u + x0 + r - x, v + y0 + r - y
        merit = score - 0.001 * (abs(du) + abs(dv)) - 0.001 * abs(angle)
        if merit > best:
            best = merit
            result = (round(dv * g), round((du - c * dv) * l), score)
    if best > 0.59 and abs(result[0]) + abs(result[1]) <= 140:
        return result


class Stabilized(Registration):
    def __init__(self, i, rgb):
        super().__init__(i, rgb)
        self.initial = super().warp(rgb)
        self.first = True
        self.shifted = False
        self.det = cv2.SIFT_create(700, contrastThreshold=0.018)
        self.ref, self.desc = self.det.detectAndCompute(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None
        )

    def warp(self, rgb):
        if self.first:
            self.first = False
            return self.initial
        if self.desc is None or len(self.desc) < 10:
            return super().warp(rgb)
        pts, d = self.det.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        if d is not None:
            pairs = [
                (pts[m.queryIdx].pt, self.ref[m.trainIdx].pt)
                for m, n in cv2.BFMatcher().knnMatch(d, self.desc, k=2)
                if m.distance < 0.76 * n.distance
            ]
            if len(pairs) >= 8:
                a, b = np.float32(pairs).transpose(1, 0, 2).copy()
                delta = np.linalg.norm(a - b, axis=1)
                if np.mean(delta < 3) > 0.35:
                    return super().warp(rgb)
                if np.median(delta) > 7 and cv2.contourArea(cv2.convexHull(a)) > 2800:
                    self.shifted = True
                    return self.initial
        return self.initial if self.shifted else super().warp(rgb)


class Camera(Stabilized):
    def __init__(self, i, rgb):
        super().__init__(i, rgb)
        if self.matrix is not None:
            p = np.float32([[40, 100, 1], [220, 100, 1], [128, 205, 1]])
            d = np.median(np.linalg.norm(p @ self.matrix.T - p[:, :2], axis=1))
            if d < (32 if describe(i).shared else 7):
                self.matrix = None
                self.initial = rgb

        self.weak = False
        with np.load(Path(__file__).with_name("context.npz")) as db:
            ref = db[str(i)].astype("float32")

        def small(im):
            return cv2.resize(
                cv2.cvtColor(im, cv2.COLOR_RGB2GRAY),
                (64, 64),
                interpolation=cv2.INTER_AREA,
            ).astype("float32")

        def similarity(a):
            edge = lambda x: cv2.Laplacian(x, cv2.CV_32F)
            x = edge(a)
            y = edge(ref)

            def corr(x, y):
                return float(
                    (x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-6)
                )

            return max(corr(x[:22, 19:45], y[:22, 19:45]), corr(x[18:56], y[18:56]))

        raw = small(rgb)
        self.conf = similarity(raw)
        if self.conf > 0.57:
            return
        if self.desc is not None:
            points, descriptors = self.cal
            pairs = cv2.BFMatcher().knnMatch(
                self.desc.astype(np.uint8), descriptors, k=2
            )
            fixed = np.array(
                [
                    self.ref[m.queryIdx].pt
                    for m, n in pairs
                    if m.distance < 0.78 * n.distance
                    and np.linalg.norm(points[m.trainIdx] - self.ref[m.queryIdx].pt)
                    < 1.6
                ],
                np.float32,
            )
            if len(fixed) >= 10 and cv2.contourArea(cv2.convexHull(fixed)) > 1650:
                return
        self.weak = True
        src = small(self.initial)
        before = similarity(src)
        a = cv2.goodFeaturesToTrack(ref.astype("uint8"), 110, 0.015, 4, blockSize=3)
        if a is None or len(a) < 14:
            return
        b, st, _ = cv2.calcOpticalFlowPyrLK(
            ref.astype("uint8"),
            src.astype("uint8"),
            a,
            None,
            winSize=(11, 11),
            maxLevel=2,
        )
        back, rev, _ = cv2.calcOpticalFlowPyrLK(
            src.astype("uint8"),
            ref.astype("uint8"),
            b,
            None,
            winSize=(11, 11),
            maxLevel=2,
        )
        good = ((st * rev).ravel() > 0) & (
            np.linalg.norm((a - back).reshape(-1, 2), axis=1) < 0.9
        )
        if good.sum() < 12:
            return
        mat, mask = cv2.estimateAffine2D(b[good], a[good], ransacReprojThreshold=1.25)
        if (
            mat is None
            or mask.sum() < max(10, 0.48 * good.sum())
            or not 0.64 < np.linalg.det(mat[:, :2]) < 1.55
        ):
            return
        if cv2.contourArea(cv2.convexHull(a[good][mask.ravel() > 0])) < 500:
            return
        mat[:, 2] *= 4
        if self.matrix is not None:
            mat = mat @ np.vstack([self.matrix, [0, 0, 1]])
        warped = cv2.warpAffine(rgb, mat, (256, 256), borderMode=cv2.BORDER_REPLICATE)
        quality = similarity(small(warped))
        if quality > max(0.36, before + 0.085, self.conf + 0.1):
            self.matrix = mat
            self.initial = warped


SOURCE = {
    1: (0, 98, 156, 8, 5.9, 3.25),
    8: (0, 65, 125, 8, 6.8, 3.65),
    **{i: (0, *p, 13, 4.25, 2.55) for i, p in CUPS.items()},
    26: (0, 174, 164, 8, 3.8, 2.45),
    35: (0, 184, 156, 14, 3.65, 2.4),
    38: (14, 208, 130, 15, 4.5, 2.6),
}
GOAL = {
    "basket": (4, 205, 132, 22, 6.4, 3.5),
    "plate": (4, 197, 185, 18, 3.45, 2.32),
    "bowl": (4, 131, 144, 13, 4.25, 2.55),
    "slot": (4, 90, 111, 24, 4.2, 2.8),
    "disk": (10, 62, 157, 16, 4, 2.5),
}


def anchors(i):
    return [SOURCE[i], GOAL[describe(i).receiver]] if i in SOURCE else []


def detect(i, rgb):
    result = {}
    if not anchors(i):
        return result
    with np.load(Path(__file__).parent / "features.npz") as models:
        for k, x, y, r, g, l in anchors(i):
            t = models[f"t{i}_{k}"]
            a = max(0, x - 70 - r)
            b = max(75, y - 52 - r)
            src = rgb[b : y + 52 + r, a : x + 70 + r]

            def match(angle):
                m = cv2.getRotationMatrix2D((r, r), angle, 1)
                tmp = (
                    cv2.warpAffine(t, m, (2 * r, 2 * r), borderMode=cv2.BORDER_REFLECT)
                    if angle
                    else t
                )
                res = cv2.matchTemplate(src, tmp, cv2.TM_CCOEFF_NORMED)
                _, s, _, (u, v) = cv2.minMaxLoc(res)
                return s, u + a + r - x, v + b + r - y, angle

            score, du, dv, angle = match(0)
            if score < 0.95:
                score, du, dv, angle = max(
                    [(score, du, dv, angle)] + [match(t) for t in (-12, 12, -24, 24)]
                )
            threshold = {
                (1, 0): 0.68,
                (8, 0): 0.68,
                (1, 4): 0.405,
                (8, 4): 0.405,
                (26, 0): 0.60,
                (38, 10): 0.55,
            }.get((i, k), 0.63)
            if k == 0 and x + du < min(37, x - 27):
                continue
            if score < threshold or np.hypot(du, dv) < 8:
                continue
            dx, dy = project(x, g, l, du, dv)
            if abs(dx) + abs(dy) > 330:
                continue
            result[k] = (dx, dy, round(score, 2), du, dv)
    return result


def walls(im):
    r, g, b = im.astype(np.int16).transpose(2, 0, 1)
    mask = (
        (b - r > 12)
        & (b < 136)
        & (g > r + 5)
        & (b > g + 4)
        & (abs((g - r) - (b - g)) < 10)
    )
    mask[:54] = False
    blobs = cv2.connectedComponentsWithStats(mask.astype("uint8"))[2][1:]
    return sorted([list(map(int, z)) for z in blobs if z[4] > 105], key=lambda e: -e[4])


def recalibrate(c, rgb):
    if not c.weak:
        return
    # Estimate an isotropic field-of-view change from the stationary gripper.
    with np.load(Path(__file__).with_name("context.npz")) as db:
        ref = db["38"].astype("float32")[:22, 19:45]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("float32")
    best = (-1.0,)
    for w in range(16, 36):
        src = cv2.resize(
            gray, (round(256 * 26 / (4 * w)),) * 2, interpolation=cv2.INTER_AREA
        )
        corr = cv2.matchTemplate(src, ref, cv2.TM_CCOEFF_NORMED)
        _, q, _, (x, y) = cv2.minMaxLoc(corr[:16])
        scale = src.shape[0] / 64
        if q > best[0]:
            best = q, scale, x, y
    score, r, x, y = best
    if score < 0.72 or abs(r - 1) < 0.15:
        return
    M = np.array(
        [[r, 0, (19 - x) * 4 + (r - 1) * 0.5], [0, r, -4 * y + (r - 1) * 0.5]],
        np.float32,
    )
    # Verify calibration on the separate burner, outside the template.
    im = cv2.warpAffine(rgb, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)
    R, G, B = im.astype(np.int16).transpose(2, 0, 1)
    v, u = np.where((R - np.maximum(G, B) > 55) & (np.indices(R.shape)[0] > 90))
    if len(u) < 120 or abs(np.median(u) - 64) > 12 or abs(np.median(v) - 155) > 12:
        return
    previous, old = c.initial, c.matrix
    c.initial = im
    c.matrix = M

    # A single template does not constrain scale tightly. Fit the baseline
    # between tool and burner and retain an existing registration if better.
    def residual(frame):
        R, G, B = frame.astype(np.int16).transpose(2, 0, 1)
        v, u = np.where((R - np.maximum(G, B) > 55) & (np.indices(R.shape)[0] > 90))
        if len(u) < 100:
            return 1e6
        return np.hypot(np.median(u) - 65, np.median(v) - 155)

    if residual(previous) < 6:
        c.initial = previous
        c.matrix = old
        return
    pivot = np.array([128, 44])
    arm = np.array([65, 155]) - pivot
    ray = np.array([np.median(u), np.median(v)]) - pivot
    factor = arm.dot(ray) / ray.dot(ray)
    M *= factor
    M[:, 2] += (1 - factor) * pivot
    M[:, 2] += 0.5 * (arm - factor * ray)
    c.initial = cv2.warpAffine(rgb, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)
