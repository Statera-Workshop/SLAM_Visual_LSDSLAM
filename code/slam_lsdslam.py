"""
LSD-SLAM - large-scale direct monocular SLAM (Engel, Schoeps, Cremers, ECCV 2014).

Direct (brightness, no key points) and SEMI-DENSE: every pixel with a strong gradient has an inverse depth and a variance.
  1. TRACKING: a new image is aligned with the keyframe. Residuals are divided by their expected variance; this includes how much an
     uncertain depth moves the pixel.
  2. DEPTH MAP: for every such pixel a short search along the epipolar line in the new image gives a new inverse depth with a variance
     (geometric error + brightness noise). It is fused with the old value like in a Kalman filter.
  3. SMOOTHING: each value becomes the weighted mean of its neighbours, unless they differ too much (depth edges are kept).
  4. NEW KEYFRAME: when the camera has moved far enough, the depth map is projected into the new keyframe.
Start: RANDOM depths with a large variance. The map converges by itself when the camera moves sideways.
Not in this file: the pose graph with similarity transforms that corrects the scale after loops.
"""
import cv2
import numpy as np
from slam_core import Room, bilinear, camera, epipolar_search, exp_so3, level_K, orthonormal, pyramid, sweep

SI2 = 2 * .012 ** 2                                              # brightness noise of a difference of two pixels


class Keyframe:
    def __init__(s, im, R, p):
        s.I, s.R, s.p = pyramid(im, 4), R, p
        gy, gx = np.gradient(im)
        s.gx, s.gy, s.g = gx, gy, np.hypot(gx, gy)
        s.D, s.V = np.zeros(im.shape), np.full(im.shape, np.inf)          # inverse depth and variance; inf = unknown

    def levels(s):
        """Depth map on all pyramid levels: mean of the known values weighted with 1 / variance."""
        W = np.where(np.isfinite(s.V), 1 / np.minimum(s.V, 1e6), 0)
        out, w, d = [], W, W * s.D
        for l in range(4):
            if l:
                w, d = [a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2] for a in (w, d)]
            out.append((d / np.maximum(w, 1e-12), np.where(w > 0, 1 / np.maximum(w, 1e-12), np.inf)))
        return out


def track(k, lv, I1, K, R, t):
    """Step 1: motion X1 = R X0 + t from the keyframe to the new image, coarse to fine."""
    for l in (3, 2, 1):
        c, (D, V) = level_K(K, l), lv[l]
        v, u = np.where(np.isfinite(V) & (D > .02))
        d, var, ref = D[v, u], V[v, u], k.I[l][v, u]
        X = np.stack([(u - c[0, 2]) / c[0, 0], (v - c[1, 2]) / c[1, 1], np.ones(len(u))], 1) / d[:, None]
        gy, gx = np.gradient(I1[l])
        for _ in range(15):
            Y = X @ R.T + t
            z = np.maximum(Y[:, 2], 1e-3)
            a, b = c[0, 0] * Y[:, 0] / z + c[0, 2], c[1, 1] * Y[:, 1] / z + c[1, 2]
            r = bilinear(I1[l], a, b) - ref
            Gx, Gy = bilinear(gx, a, b) * c[0, 0], bilinear(gy, a, b) * c[1, 1]
            ok = np.isfinite(r) & np.isfinite(Gx) & np.isfinite(Gy) & (Y[:, 2] > .05)
            if ok.sum() < 50:
                return R, t, 9., 0.
            dY = np.stack([Gx / z, Gy / z, -(Gx * Y[:, 0] + Gy * Y[:, 1]) / z ** 2], 1)[ok]
            dr = (dY * (-(X[ok] @ R.T) / d[ok, None])).sum(1)              # change of the residual with the inverse depth
            s = np.sqrt(SI2 + dr ** 2 * np.minimum(var[ok], 1.))
            e = r[ok] / s
            w = np.where(abs(e) < 1.5, 1., 1.5 / np.maximum(abs(e), 1e-9)) / s ** 2
            J = np.concatenate([np.cross(Y[ok], dY), dY], 1)
            x = -np.linalg.solve((J * w[:, None]).T @ J + 1e-6 * np.eye(6), (J * w[:, None]).T @ r[ok])
            dR = exp_so3(x[:3])
            R, t = dR @ R, dR @ t + x[3:]
            if np.linalg.norm(x) < 1e-6:
                break
    return orthonormal(R), t, float(np.mean(abs(r[ok]))), float(ok.mean())


def observe(k, im, K, R, t):
    """Step 2: stereo between the keyframe and the new image for all pixels with a strong gradient."""
    h, w = im.shape
    m = k.g > .02
    m[:8], m[-8:], m[:, :8], m[:, -8:] = False, False, False, False
    v, u = np.where(m)
    U = np.stack([u, v], 1).astype(float)
    o = R.T @ -t                                                              # epipolar direction in the keyframe
    e = np.stack([o[0] * K[0, 0] - (U[:, 0] - K[0, 2]) * o[2], o[1] * K[1, 1] - (U[:, 1] - K[1, 2]) * o[2]], 1)
    L = np.linalg.norm(e, axis=1)
    e = e / np.maximum(L, 1e-9)[:, None]
    gl = k.gx[v, u] * e[:, 0] + k.gy[v, u] * e[:, 1]                          # gradient along the line: only this part helps
    ok = (abs(gl) > .012) & (L > 1e-6)
    U, e, gl, v, u = U[ok], e[ok], gl[ok], v[ok], u[ok]
    d, V = k.D[v, u], k.V[v, u]
    new = ~np.isfinite(V)
    med = np.median(k.D[np.isfinite(k.V)])
    s = np.sqrt(np.where(new, 1., V))
    lo, hi = np.where(new, .25 * med, np.maximum(d - 2 * s, .02)), np.where(new, 3. * med, d + 2 * s)
    pat = e[:, None] * np.array([-2, -1, 0, 1, 2.])[None, :, None]
    x, err, second, gain = epipolar_search(k.I[0], U, pat, im, R, t, K, lo, hi)
    var = (.35 ** 2 + SI2 / gl ** 2) / np.maximum(gain, 1e-6) ** 2             # step 2: pixel error -> error of the inverse depth
    edge = (x - lo < 1e-9) | (hi - x < 1e-9)
    use = (gain * (hi - lo) > 1.) & (err < 6 * SI2 + 2e-4) & np.isfinite(var) & (~new | (second > 1.8)) & ~edge
    bad = (gain * (hi - lo) > 1.) & (err > .004) & ~new
    k.V[v[bad], u[bad]] *= 1.5                                                # does not fit: trust it less
    j = use & new
    k.D[v[j], u[j]], k.V[v[j], u[j]] = x[j], var[j]
    j = use & ~new
    a = 1 / (1 / V[j] + 1 / var[j])                                           # Kalman fusion
    k.D[v[j], u[j]], k.V[v[j], u[j]] = a * (d[j] / V[j] + x[j] / var[j]), a * 1.01
    k.V[k.V > 1.5 * max(med, .3) ** 2] = np.inf


def smooth(k, fill=False):
    """Step 3: weighted mean over 3 x 3 neighbours that agree within two standard deviations; optionally fills small holes."""
    D, V = k.D, k.V
    known = np.isfinite(V)
    sw, sd, n = np.zeros_like(D), np.zeros_like(D), np.zeros_like(D)
    Vf = np.where(known, V, 1e9)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            d, q, a = (np.roll(np.roll(x, dy, 0), dx, 1) for x in (D, Vf, known))
            ok = a & (~known | ((d - D) ** 2 < 4 * (q + Vf)))
            w = ok / (q + .001 * (dx * dx + dy * dy) * np.maximum(D, d) ** 2)
            sw, sd, n = sw + w, sd + w * d, n + ok
    m = known & (n > 1)
    k.D = np.where(m, sd / np.maximum(sw, 1e-12), D)
    if fill:
        f = ~known & (n >= 4) & (k.g > .02)
        k.D, k.V = np.where(f, sd / np.maximum(sw, 1e-12), k.D), np.where(f, 2 * n / np.maximum(sw, 1e-12), k.V)
    k.V = np.where(known & (n <= 1), np.inf, k.V)


def propagate(k, im, K, R, t):
    """Step 4: every known depth is moved into the new keyframe; the nearer surface wins."""
    h, w = im.shape
    n = Keyframe(im, orthonormal(k.R @ R.T), k.p - k.R @ R.T @ t)
    v, u = np.where(np.isfinite(k.V) & (k.D > .02))
    d, V = k.D[v, u], k.V[v, u]
    Y = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))], 1) / d[:, None] @ R.T + t
    q = 1 / np.maximum(Y[:, 2], 1e-3)
    a, b = np.round(K[0, 0] * Y[:, 0] * q + K[0, 2]).astype(int), np.round(K[1, 1] * Y[:, 1] * q + K[1, 2]).astype(int)
    ok = (Y[:, 2] > .05) & (a >= 0) & (b >= 0) & (a < w) & (b < h)
    ok[ok] &= abs(im[b[ok], a[ok]] - k.I[0][v[ok], u[ok]]) < .12                # hidden or wrong points look different
    o = np.where(ok)[0]
    o = o[np.argsort(q[o])]                                                    # far first, near ones overwrite them
    n.D[b[o], a[o]] = q[o]
    n.V[b[o], a[o]] = (q[o] / d[o]) ** 4 * V[o] + (.01 * q[o]) ** 2
    smooth(n, True)
    return n


def run(seed):
    rng = np.random.RandomState(seed)
    room, (K, wh), gt = Room(seed), camera(), sweep(240)
    im = room.render(*gt[0], K, wh, .01, rng)[0]
    k = Keyframe(im, np.eye(3), np.zeros(3))
    m = k.g > .02
    k.D[m], k.V[m] = rng.uniform(.6, 1.4, m.sum()), .25                        # random start
    R, t, vR, vt = np.eye(3), np.zeros(3), np.eye(3), np.zeros(3)
    est, nkey, errs = [np.zeros(3)], 1, []
    for i in range(1, len(gt)):
        im = room.render(*gt[i], K, wh, .01, rng)[0]
        I1, lv = pyramid(im, 4), k.levels()
        a = track(k, lv, I1, K, R, t)
        b = track(k, lv, I1, K, vR @ R, vR @ t + vt)                           # with and without constant velocity: keep the better fit
        c = min((a, b), key=lambda q: q[2] + (1 - q[3]) * .05)
        vR, vt = c[0] @ R.T, c[1] - c[0] @ R.T @ t
        R, t = c[0], c[1]
        errs.append(c[2])
        est.append(k.p - k.R @ R.T @ t)
        observe(k, im, K, R, t)
        smooth(k)
        med = np.median(k.D[np.isfinite(k.V)])
        if np.linalg.norm(t) * med > .09 or c[3] < .75:
            k = propagate(k, im, K, R, t)
            R, t, nkey = np.eye(3), np.zeros(3), nkey + 1
    return est, [p for _, p in gt], dict(keyframes=nkey, known_pixels_last_keyframe=int(np.isfinite(k.V).sum()), mean_brightness_error=float(np.mean(errs)))
