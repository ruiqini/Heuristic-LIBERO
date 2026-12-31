import cv2, numpy as np
from scene import describe
from pathlib import Path


def register(c, i, rgb):
    if describe(i).shared or not c.weak:
        return
    with np.load(Path(__file__).with_name("context.npz")) as bank:
        ref = bank[str(i)].astype("float32")
    gray = cv2.resize(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA
    ).astype("float32")

    def grad(a):
        return a - cv2.GaussianBlur(a, (9, 9), 1.6)

    def score(img):
        a = grad(img)
        b = grad(ref)
        out = []
        for r in (np.s_[0:22, 15:49], np.s_[23:54, 5:59]):
            x, y = a[r], b[r]
            out.append(
                x.ravel() @ y.ravel() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-6)
            )
        return min(out) + 0.3 * max(out)

    baseline = score(
        cv2.resize(
            cv2.cvtColor(c.initial, cv2.COLOR_RGB2GRAY),
            (64, 64),
            interpolation=cv2.INTER_AREA,
        ).astype("float32")
    )
    best = baseline
    M = None
    for scale in [0.75, 1.0, 1.25]:
        temp = cv2.resize(ref[:22, 16:48], None, fx=scale, fy=scale)
        _, _, _, (x, y) = cv2.minMaxLoc(
            cv2.matchTemplate(gray[:37], temp, cv2.TM_CCOEFF_NORMED)
        )
        A = np.float32([[scale, 0, x - 16 * scale], [0, scale, y]])
        try:
            z, A = cv2.findTransformECC(
                ref, gray, A, cv2.MOTION_AFFINE, (3, 50, 0.0002), None, 3
            )
        except cv2.error:
            continue
        sig = np.linalg.svd(A[:, :2], compute_uv=False)
        if sig.min() < 0.58 or sig.max() > 1.45 or sig.max() / sig.min() > 1.28:
            continue
        W = cv2.invertAffineTransform(A)
        v = score(cv2.warpAffine(gray, W, (64, 64), borderMode=cv2.BORDER_REPLICATE))
        if v > best:
            best = v
            M = W
    if M is None or best < max(0.34, baseline + 0.14):
        return
    M[:, 2] *= 4
    c.matrix = M
    c.initial = cv2.warpAffine(rgb, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)
    c.corrected = True
