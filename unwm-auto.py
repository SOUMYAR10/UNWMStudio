#!/usr/bin/env python3
"""
unwm-auto.py - translucent watermark remover for manga / manhwa / manhua pages.

HOW IT WORKS
  A translucent watermark is blended into the page like this:
        page_pixel = (1 - A) * original_pixel + A * W
  (A = watermark opacity 0..1, W = watermark colour). If we know A and W we can
  solve for original_pixel. Leftover "outlines" happen when A/W/position are
  slightly wrong or the page was JPEG-compressed. This tool therefore:
    1. builds an accurate watermark (RGBA PNG) from samples      [extract-*]
    2. per page, detects copies and fits each copy's position, scale, and
       opacity independently before removing it with that instance's model    [remove]
    3. cleans the faint edge halo in flat areas (white bubbles, margins)

COMMANDS
  extract-pair   --white a.png --black b.png --out wm.png
  extract-pages  --pages DIR --box x,y,w,h --out wm.png
  remove         --wm wm.png --input PAGES --output OUT [--pos x,y | --corner br --margin 20,20]
                 detects scale automatically and fits each detected copy independently;
                 --scale-ref is optional when the source width is known
  bulk-replace   --wm wm.png --input ROOT [--corner br --margin 0,17]
                 recursively stages pages then replaces them in place, preserving names
  inpaint        --input PAGES --output OUT (--rect x,y,w,h | --wm wm.png ...)   (for opaque marks)

Requires: pip install numpy opencv-python
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

EXTS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff')
MIN_GAIN = 0.01  # a move must cut edge energy by >1% (else it's just JPEG noise)
AMAX = 0.97  # never divide by less than (1-AMAX); fully opaque pixels are inpainted


# ----------------------------------------------------------------------------- IO
def read_raw(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"Cannot read image: {path}")
    return img


def read_img(path):
    """-> float32 BGR, 0..255 (alpha, if any, is flattened on white)."""
    img = read_raw(path)
    k = 255.0 / 65535.0 if img.dtype == np.uint16 else 1.0
    img = img.astype(np.float32) * k
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        a = img[..., 3:4] / 255.0
        img = img[..., :3] * a + 255.0 * (1 - a)
    return np.ascontiguousarray(img)


def write_img(path, img):
    ext = os.path.splitext(path)[1].lower() or '.png'
    if ext in ('.jpg', '.jpeg'):
        params = [cv2.IMWRITE_JPEG_QUALITY, 97]
    elif ext == '.webp':
        params = [cv2.IMWRITE_WEBP_QUALITY, 95]
    else:
        params = []
    ok, buf = cv2.imencode(ext, np.clip(np.rint(img), 0, 255).astype(np.uint8), params)
    if not ok:
        sys.exit(f"Cannot write {path}")
    buf.tofile(path)


def read_wm(path, floor=0.0):
    """RGBA PNG -> (alpha HxW 0..1, premultiplied colour HxWx3 0..255).
    floor: alpha values below it are zeroed (removes faint haze around the logo)."""
    img = read_raw(path)
    if img.ndim != 3 or img.shape[2] != 4:
        sys.exit("Watermark file must be an RGBA PNG (with transparency).")
    d = 65535.0 if img.dtype == np.uint16 else 255.0
    a = img[..., 3].astype(np.float32) / d
    col = img[..., :3].astype(np.float32) * (255.0 / d)
    if floor > 0:
        a = np.where(a < floor, 0, a).astype(np.float32)
    return a, col * a[..., None]


def write_wm(path, a, aw):
    col = aw / np.maximum(a, 1e-4)[..., None]
    out = np.dstack([np.clip(col / 255.0 * 65535, 0, 65535),
                     np.clip(a * 65535, 0, 65535)]).astype(np.uint16)
    ok, buf = cv2.imencode('.png', out)
    if not ok:
        sys.exit(f"Cannot write {path}")
    buf.tofile(path)


def list_inputs(p):
    if os.path.isdir(p):
        fs = sorted(f for f in glob.glob(os.path.join(p, '*')) if f.lower().endswith(EXTS))
    else:
        fs = [p]
    if not fs:
        sys.exit(f"No images found in {p}")
    return fs


def xy(s):
    a, b = s.split(',')
    return float(a), float(b)


def xywh(s):
    return [int(float(v)) for v in s.split(',')]


# ------------------------------------------------------------------- extraction
def finish_wm(a, aw, thr=0.008):
    a = np.clip(a, 0, 1)
    a[a < thr] = 0
    aw = np.clip(aw, 0, 255) * (a > 0)[..., None]
    aw = np.minimum(aw, 255 * a[..., None])  # colour can't exceed 255
    return a.astype(np.float32), aw.astype(np.float32)


def trim(a, aw, pad=2):
    ys, xs = np.where(a > 0.02)
    if len(ys) == 0:
        sys.exit("No watermark found in the samples (alpha is empty). Check the box / images.")
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, a.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, a.shape[1])
    return a[y0:y1, x0:x1], aw[y0:y1, x0:x1], x0, y0


def from_pair(ow, ob, bgw=255.0, bgb=0.0):
    """ow = watermark on white bg, ob = watermark on black bg (same size, aligned)."""
    a = 1.0 - (ow - ob).mean(-1) / (bgw - bgb)
    aw = ob - (1 - a)[..., None] * bgb
    return finish_wm(a, aw)


def cmd_extract_pair(args):
    ow, ob = read_img(args.white), read_img(args.black)
    if ow.shape != ob.shape:
        sys.exit(f"The two samples must be the same size and perfectly aligned "
                 f"(got {ow.shape[:2]} vs {ob.shape[:2]}). Crop both identically.")
    a, aw = from_pair(ow, ob)
    a, aw, x0, y0 = trim(a, aw)
    write_wm(args.out, a, aw)
    print(f"Saved {args.out}  ({a.shape[1]}x{a.shape[0]}px, max opacity {a.max():.2f}).")
    print(f"The watermark starts {x0},{y0} px inside your samples.")


def cmd_extract_pages(args):
    x, y, w, h = xywh(args.box)
    stack = []
    for f in list_inputs(args.pages):
        img = read_img(f)
        if y + h > img.shape[0] or x + w > img.shape[1]:
            print(f"  skip {os.path.basename(f)} (box outside image)")
            continue
        stack.append(img[y:y + h, x:x + w])
    if len(stack) < 8:
        sys.exit(f"Need at least ~8 pages with the SAME size and watermark position "
                 f"(got {len(stack)}); 30+ is much better.")
    stack = np.stack(stack)
    hi = np.percentile(stack, args.hi, axis=0)  # ~ watermark over white paper
    lo = np.percentile(stack, args.lo, axis=0)  # ~ watermark over black ink
    a, aw = from_pair(hi, lo)
    # Safety gate: where no page had black ink, 'lo' is wrong and fake alpha appears.
    # Keep only alpha blobs that are really visible over white paper (255 - hi > 0).
    seen = (255 - hi).max(-1) > 7
    support = cv2.morphologyEx((a > 0.02).astype(np.uint8), cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab = cv2.connectedComponents(support, connectivity=8)
    keep = np.isin(lab, np.unique(lab[seen & (support > 0)]))
    dropped = int(((a > 0.02) & ~keep).sum())
    if dropped:
        print(f"  removed {dropped} px of unreliable alpha (no page showed pure black/white there)")
    a, aw = a * keep, aw * keep[..., None]
    a, aw, x0, y0 = trim(a, aw)
    write_wm(args.out, a, aw)
    print(f"Saved {args.out} from {len(stack)} pages ({a.shape[1]}x{a.shape[0]}px, max opacity {a.max():.2f}).")
    print(f"Watermark top-left in page coordinates: --pos {x + x0},{y + y0}")
    print("Tip: this statistical estimate assumes some pages have pure white AND pure black "
          "under the watermark. If results show a ghost, use extract-pair with 2 real samples.")


# -------------------------------------------------------------------- placement
def layer(wa, waw, x, y, roi):
    """Render watermark with top-left at float (x,y) into ROI canvas -> (alpha, premult colour)."""
    rx0, ry0, rx1, ry1 = roi
    rw, rh = rx1 - rx0, ry1 - ry0
    h, w = wa.shape
    ix, iy = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - ix, y - iy
    pa, paw, ox, oy = wa, waw, ix, iy
    if fx > 1e-4 or fy > 1e-4:
        P = 2
        pa = cv2.copyMakeBorder(wa, P, P, P, P, cv2.BORDER_CONSTANT, value=0)
        paw = cv2.copyMakeBorder(waw, P, P, P, P, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        M = np.float32([[1, 0, fx], [0, 1, fy]])
        pa = cv2.warpAffine(pa, M, (w + 2 * P, h + 2 * P), flags=cv2.INTER_CUBIC)
        paw = cv2.warpAffine(paw, M, (w + 2 * P, h + 2 * P), flags=cv2.INTER_CUBIC)
        pa = np.clip(pa, 0, 1)
        paw = np.maximum(paw, 0)
        ox, oy = ix - P, iy - P
    ph, pw = pa.shape
    a = np.zeros((rh, rw), np.float32)
    aw = np.zeros((rh, rw, 3), np.float32)
    x0, x1 = max(ox, rx0), min(ox + pw, rx1)
    y0, y1 = max(oy, ry0), min(oy + ph, ry1)
    if x1 > x0 and y1 > y0:
        a[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = pa[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        aw[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = paw[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    return a, aw


def invert(crop, a, aw, g=1.0, clip=True):
    """Solve original = (page - A*W) / (1 - A), with opacity gain g."""
    a2 = np.minimum(a * g, AMAX)
    aw2 = aw * (a2 / np.maximum(a, 1e-6))[..., None]
    rec = (crop - aw2) / (1 - a2)[..., None]
    return (np.clip(rec, 0, 255) if clip else rec), a2


def grad_energy(rec, wmask, sigma=0.0):
    """Edge energy summed over colour channels (so complementary colour ghosts are seen too)."""
    g = rec
    if sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), sigma)
    gx = np.abs(g[:-1, 1:] - g[:-1, :-1]).sum(-1)
    gy = np.abs(g[1:, :-1] - g[:-1, :-1]).sum(-1)
    m = wmask[:-1, :-1]
    return float((m * (gx + gy)).sum() / (m.sum() + 1e-6)) / 3.0


def residual_projection(rec, gax, gay):
    """How much watermark-shaped edge is left? (signed, all channels; 0 = none)."""
    gx = np.zeros_like(rec)
    gy = np.zeros_like(rec)
    gx[:, :-1] = rec[:, 1:] - rec[:, :-1]
    gy[:-1, :] = rec[1:, :] - rec[:-1, :]
    return float((gx * gax[..., None] + gy * gay[..., None]).sum() / (3 * (gax ** 2 + gay ** 2).sum() + 1e-9))


def locate(img, a, topk=10):
    """Candidate watermark positions via edge-shape correlation (flat windows ignored)."""
    def mag(z):
        gx, gy = cv2.Sobel(z, cv2.CV_32F, 1, 0), cv2.Sobel(z, cv2.CV_32F, 0, 1)
        return cv2.magnitude(gx, gy)
    h, w = a.shape
    H, W = img.shape[:2]
    if H < h or W < w:
        return []
    mi = mag(img.mean(-1))
    res = cv2.matchTemplate(mi, mag(a), cv2.TM_CCOEFF_NORMED)
    S = cv2.integral(mi)
    rh, rw = res.shape
    win = (S[h:h + rh, w:w + rw] - S[0:rh, w:w + rw] - S[h:h + rh, 0:rw] + S[0:rh, 0:rw]) / (w * h)
    res[win < 2.5] = -1                        # flat window: correlation is meaningless
    out = []
    for _ in range(topk):
        _, mx, _, (x, y) = cv2.minMaxLoc(res)
        if mx <= 0:
            break
        out.append((float(x), float(y), mx))
        res[max(0, y - h // 2):y + h // 2 + 1, max(0, x - w // 2):x + w // 2 + 1] = -1
    return out


def polish(rec, a, opaque_thr, flat_tol=6.0, dev_tol=48.0, ghost=True):
    """Remove faint edge halo / unreliable opaque pixels, only where the surroundings are flat."""
    band = (a > 0.012).astype(np.uint8)
    if not band.any():
        return rec
    ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    band_d = cv2.dilate(band, ell(5))
    rec8 = np.clip(rec, 0, 255).astype(np.uint8)
    ref = cv2.inpaint(rec8, band_d, 4, cv2.INPAINT_TELEA).astype(np.float32)

    ring = ((cv2.dilate(band_d, ell(25)) > 0) & (band_d == 0)).astype(np.float32)
    g = rec.mean(-1)
    ks = (31, 31)
    cnt = cv2.boxFilter(ring, -1, ks, normalize=False)
    c = np.maximum(cnt, 1)
    m1 = cv2.boxFilter(g * ring, -1, ks, normalize=False) / c
    m2 = cv2.boxFilter(g * g * ring, -1, ks, normalize=False) / c
    flat = (cnt >= 30) & ((m2 - m1 * m1) < flat_tol ** 2)

    dev = np.abs(rec - ref).max(-1)
    unreliable = cv2.dilate((a > opaque_thr).astype(np.uint8), ell(3)) > 0
    repl = (band_d > 0) & ((flat & (dev < dev_tol)) | unreliable)
    m = cv2.GaussianBlur(repl.astype(np.float32), (0, 0), 1.0)[..., None]
    out = rec * (1 - m) + ref * m
    if ghost:
        out = ghost_clean(out, ref, band_d)
    return out


def ghost_clean(rec, ref, band):
    """Faint leftovers (small deviations from the smooth surroundings) are template errors, not artwork:
    pull them to the smooth estimate. Real details deviate strongly and are left alone."""
    lab = cv2.cvtColor(np.clip(rec, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    rlab = cv2.cvtColor(np.clip(ref, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    dl = np.abs(lab[..., 0] - rlab[..., 0])
    dc = np.linalg.norm(lab[..., 1:] - rlab[..., 1:], axis=-1)
    wl = np.clip((12.0 - dl) / 10.0, 0, 1)        # gently fade faint brightness ghosts
    wc = np.clip((40.0 - dc) / 32.0, 0, 1)     # gently fade faint colour ghosts
    inb = cv2.GaussianBlur((band > 0).astype(np.float32), (0, 0), 1.0)
    # Do not smooth high-contrast artwork edges while reducing low-contrast residue.
    dev = np.abs(rec - ref).max(-1)
    inb *= np.clip((40.0 - dev) / 12.0, 0, 1)
    out = lab.copy()
    out[..., 0] = lab[..., 0] * (1 - wl * inb) + rlab[..., 0] * wl * inb
    out[..., 1:] = lab[..., 1:] * (1 - (wc * inb)[..., None]) + rlab[..., 1:] * (wc * inb)[..., None]
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR) * 255.0


def nominal_pos(args, W, H, w, h, s):
    if args.pos:
        return args.pos[0] * s, args.pos[1] * s
    if args.corner:
        mx, my = (args.margin[0] * s, args.margin[1] * s)
        return {'tl': (mx, my), 'tr': (W - w - mx, my),
                'bl': (mx, H - h - my), 'br': (W - w - mx, H - h - my)}[args.corner]
    return None


class ScaledWM:
    """Watermark resized on demand (cached)."""

    def __init__(self, wm):
        self.wm, self.cache = wm, {}

    def get(self, sc):
        k = round(sc * 2000)
        if k not in self.cache:
            wa, waw = self.wm
            if abs(sc - 1) < 5e-4:
                self.cache[k] = (wa, waw)
            else:
                size = (max(2, round(wa.shape[1] * sc)), max(2, round(wa.shape[0] * sc)))
                itp = cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC
                r, rw = cv2.resize(wa, size, interpolation=itp), cv2.resize(waw, size, interpolation=itp)
                self.cache[k] = (np.clip(r, 0, 1), np.maximum(rw, 0))
        return self.cache[k]


def fit_instance(img, wms, s0, x, y, args):
    """Fit position (sub-pixel), scale and opacity of ONE watermark instance near (x, y)."""
    H, W = img.shape[:2]
    wa, waw = wms.get(s0)
    h, w = wa.shape
    R = args.search
    pad = R + 4 + int(0.10 * max(w, h))
    cx0, cy0 = x + w / 2.0, y + h / 2.0
    roi = (max(0, int(cx0 - w / 2) - pad), max(0, int(cy0 - h / 2) - pad),
           min(W, int(cx0 + w / 2) + pad + 1), min(H, int(cy0 + h / 2) + pad + 1))
    if roi[2] - roi[0] < 4 or roi[3] - roi[1] < 4:
        return None
    crop = img[roi[1]:roi[3], roi[0]:roi[2]]
    a_nom, _ = layer(wa, waw, x, y, roi)
    wmask = cv2.dilate((a_nom > 0.02).astype(np.float32),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if wmask.sum() < 1:
        return None

    def render(cx, cy, sc, roi_=None):
        a_, aw_ = wms.get(sc)
        return layer(a_, aw_, cx - a_.shape[1] / 2.0, cy - a_.shape[0] / 2.0, roi_ or roi)

    def cost(cx, cy, sc, g, sigma=0.0):
        a, aw = render(cx, cy, sc)
        return grad_energy(invert(crop, a, aw, g, clip=False)[0], wmask, sigma)

    cx, cy, sc, g = cx0, cy0, s0, args.gain
    gsig = False
    raw = grad_energy(crop, wmask) + 1e-6
    if not args.no_align:
        # (1) coarse integer position search with a blurred (forgiving) cost
        bcx, bcy = int(np.floor(cx + 0.5)), int(np.floor(cy + 0.5))
        best = cost(bcx, bcy, sc, g, 1.2)
        ox, oy = bcx, bcy
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                c = cost(ox + dx, oy + dy, sc, g, 1.2)
                if c < best * (1 - MIN_GAIN):
                    best, bcx, bcy = c, ox + dx, oy + dy
        cx, cy = float(bcx), float(bcy)
        # (2) joint position + scale refinement, coarse to fine
        for step, dsc, sigma in ((0.5, 0.04, 1.2), (0.25, 0.02, 0.6), (0.125, 0.01, 0.0), (0.0625, 0.005, 0.0)):
            best = cost(cx, cy, sc, g, sigma)
            for _ in range(12):
                cands = [(cx + step, cy, sc), (cx - step, cy, sc), (cx, cy + step, sc), (cx, cy - step, sc),
                         (cx + step, cy + step, sc), (cx - step, cy - step, sc),
                         (cx + step, cy - step, sc), (cx - step, cy + step, sc),
                         (cx, cy, sc * (1 + dsc)), (cx, cy, sc * (1 - dsc))]
                if args.no_scale_fit:
                    cands = cands[:8]
                span = max(0.0, float(getattr(args, 'fit_scale_span', 0.15)))
                cands = [c for c in cands if (1.0 - span) * s0 <= c[2] <= (1.0 + span) * s0]  # keep scale plausible
                costs = [cost(*c, g, sigma) for c in cands]
                i = int(np.argmin(costs))
                if costs[i] < best * (1 - MIN_GAIN / 2):
                    best = costs[i]
                    cx, cy, sc = cands[i]
                else:
                    break
        # (3) opacity: gain at which no watermark-shaped edge is left
        a_f, aw_f = render(cx, cy, sc)
        gax = np.zeros_like(a_f)
        gay = np.zeros_like(a_f)
        gax[:, :-1] = a_f[:, 1:] - a_f[:, :-1]
        gay[:-1, :] = a_f[1:, :] - a_f[:-1, :]
        gs = np.arange(0.6, 1.401, 0.05) * args.gain
        rs = np.array([residual_projection(invert(crop, a_f, aw_f, gg, clip=False)[0], gax, gay) for gg in gs])
        cross = [i for i in range(len(gs) - 1) if rs[i] * rs[i + 1] < 0]
        rec1 = invert(crop, a_f, aw_f, args.gain, clip=False)[0]
        null = [residual_projection(rec1, np.roll(gax, (dy, dx), (0, 1)), np.roll(gay, (dy, dx), (0, 1)))
                for dy in (-17, 0, 17) for dx in (-23, 23)]
        if cross and abs(residual_projection(rec1, gax, gay)) > 4 * (np.std(null) + 1e-3):
            i = min(cross, key=lambda k: abs(gs[k] + gs[k + 1] - 2 * args.gain))
            g_new = gs[i] - rs[i] * (gs[i + 1] - gs[i]) / (rs[i + 1] - rs[i])
            if abs(g_new - args.gain) > 0.04:
                g, gsig = float(g_new), True
    ratio = cost(cx, cy, sc, g) / raw
    return dict(cx=cx, cy=cy, sc=sc, g=g, gsig=gsig, ratio=ratio, roi=roi, render=render)


def apply_instance(img, inst, args, wms):
    H, W = img.shape[:2]
    a0, _ = wms.get(inst['sc'])
    h, w = a0.shape
    pad = 20
    roi = (max(0, int(inst['cx'] - w / 2) - pad), max(0, int(inst['cy'] - h / 2) - pad),
           min(W, int(inst['cx'] + w / 2) + pad + 1), min(H, int(inst['cy'] + h / 2) + pad + 1))
    crop = img[roi[1]:roi[3], roi[0]:roi[2]]
    a, aw = inst['render'](inst['cx'], inst['cy'], inst['sc'], roi)
    rec, a_used = invert(crop, a, aw, inst['g'])
    if not args.no_polish:
        rec = polish(rec, a_used, args.opaque, ghost=not args.no_ghost_clean)
    img[roi[1]:roi[3], roi[0]:roi[2]] = rec


def close(i, j, xtol=2.5, stol=0.04):
    return abs(i['cx'] - j['cx']) <= xtol and abs(i['sc'] - j['sc']) <= stol * j['sc']


def pick_group(insts, args):
    """Real copies agree on x position and scale. Take the biggest mutually consistent group.
    Weak groups need separated repeated hits; a strong match may stand alone."""
    best, best_key = [], None
    for c in insts:
        if c['ratio'] > args.follow:
            continue
        grp = [i for i in insts if i['ratio'] <= args.follow and close(i, c, 1.5, 0.03)]
        if grp and min(i['ratio'] for i in grp) > args.accept:
            # Weak matches count only when they recur across the strip; nearby art can
            # otherwise produce a same-x cluster that resembles a watermark.
            span = max(i['cy'] for i in grp) - min(i['cy'] for i in grp)
            min_span = 4.0 * 110.0 * float(np.median([i['sc'] for i in grp]))
            if len(grp) < 2 or span < min_span:
                continue
        key = (len(grp), -float(np.mean([i['ratio'] for i in grp])))
        if best_key is None or key > best_key:
            best, best_key = grp, key
    if not best:
        return []
    if min(i['ratio'] for i in best) > args.accept and len(best) < 2:
        return []
    anchor = min(best, key=lambda i: i['ratio'])
    return [i for i in insts if i is anchor or (close(i, anchor) and i['ratio'] <= args.follow)]


def fill_periodic(img, wms, accepted, insts, args):
    """Copies repeat at a fixed interval (stitched strips). Check the predicted positions."""
    if len(accepted) < 2:
        return []
    H = img.shape[0]
    cx = float(np.median([i['cx'] for i in accepted]))
    sc = float(np.median([i['sc'] for i in accepted]))
    wa, _ = wms.get(sc)
    h, w = wa.shape
    ys = sorted(i['cy'] for i in accepted)
    dmin = min(np.diff(ys))
    if dmin < 1.3 * h:
        return []
    cache = {}
    pargs = argparse.Namespace(**vars(args))
    pargs.search = 2                      # we already know roughly where to look

    def probe(y):
        k = int(round(y))
        if k not in cache:
            i = fit_instance(img, wms, sc, cx - w / 2.0, y - h / 2.0, pargs)
            ok = (i is not None and abs(i['cy'] - y) <= 2.5 and abs(i['cx'] - cx) <= 2.5
                  and abs(i['sc'] - sc) <= 0.04 * sc and i['ratio'] <= args.fill)
            cache[k] = (i, ok)
        return cache[k]

    best = None
    diffs = np.diff(ys)
    steady = len(ys) >= 3 and all(abs(d - round(d / dmin) * dmin) < 3 + 0.01 * d for d in diffs)
    for k in range(1, 2 if steady else 9):
        p = dmin / k
        if p < 1.3 * h:
            break
        pred = []
        y = ys[0]
        while y - p > -h / 2:
            y -= p
        while y < H + h / 2:
            if all(abs(y - a) > 0.3 * p for a in ys):
                pred.append(y)
            y += p
        if not pred:
            continue
        res = [probe(y) for y in pred]
        score = sum(1 for _, ok in res) and sum(1 if ok else -1 for _, ok in res)
        if best is None or score > best[0]:
            best = (score, [i for i, ok in res if ok])
    if best is None or best[0] <= 0:
        return []
    return [i for i in best[1] if not any(abs(i['cy'] - a['cy']) < 0.3 * dmin / 8 for a in accepted)]


def pick_instances(cands, xtol=16, binw=16):
    """Select a horizontal cluster whose hits repeat down the page."""
    if len(cands) <= 1:
        return cands
    groups = []
    for anchor in cands:
        grp = [c for c in cands if abs(c[0] - anchor[0]) <= xtol]
        if len(grp) < 2:
            continue
        scales = [c[3] for c in grp]
        span = max(c[1] for c in grp) - min(c[1] for c in grp)
        min_span = 4.0 * 110.0 * float(np.median(scales))
        if span < min_span:
            continue
        # Count distinct vertical hits so nearby logo-like art can't dominate.
        ys = sorted(c[1] for c in grp)
        distinct = [ys[0]]
        for y in ys[1:]:
            if y - distinct[-1] > 0.45 * 110.0 * float(np.median(scales)):
                distinct.append(y)
        if len(distinct) < 2:
            continue
        score = (len(distinct), span, sum(c[2] for c in grp))
        groups.append((score, grp))
    if not groups:
        return sorted(cands, key=lambda c: c[2], reverse=True)[:12]
    chosen = max(groups, key=lambda item: item[0])[1]
    # A cluster of weak art hits can outvote the real watermark. Never drop the
    # strongest individual detection; it is the one worth fitting.
    best = max(cands, key=lambda c: c[2])
    if best not in chosen:
        chosen = [best] + chosen
    return chosen


def locate_scales(img, wms, args, s0):
    """Search a compact scale band, using a thumbnail for fast candidate detection."""
    if args.scale_ref:
        span = max(0.0, float(getattr(args, 'scale_hint_span', 0.0)))
        if span > 0:
            step = max(0.008, span / 2.0)
            scales = sorted(set(round(float(s0 * (1.0 + k)), 4)
                                for k in np.arange(-span, span + step * 0.5, step)))
        else:
            scales = [s0]
    else:
        base_w = wms.wm[0].shape[1]
        center = 0.337 * img.shape[1] / max(1, base_w)
        lo = max(args.scale_min, center - args.auto_scale_tolerance)
        hi = min(args.scale_max, center + args.auto_scale_tolerance)
        center = min(max(center, args.scale_min), args.scale_max)
        step = max(0.01, float(args.auto_scale_step))
        scales = list(np.arange(lo, hi + step * 0.5, step, dtype=np.float32))
        scales.append(center)
        scales = sorted(set(round(float(sc), 4) for sc in scales))

    ds = args.locate_scale
    if not 0 < ds <= 1:
        ds = 1.0
    H, W = img.shape[:2]
    dw, dh = max(2, round(W * ds)), max(2, round(H * ds))
    small_img = img if ds == 1 else cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)
    found = []
    for sc in scales:
        wa, _ = wms.get(sc)
        detect = np.where(wa >= args.alpha_floor, wa, 0).astype(np.float32)
        if ds != 1:
            detect = cv2.resize(detect, (max(2, round(detect.shape[1] * ds)),
                                         max(2, round(detect.shape[0] * ds))),
                                interpolation=cv2.INTER_AREA)
        for x, y, score in locate(small_img, detect, topk=args.scale_topk):
            if score < args.min_ncc:
                continue
            h, w = wa.shape
            cx = x / ds + w / 2.0
            cy = y / ds + h / 2.0
            if not args.no_x_prior:
                expected_cx = W - w / 2.0
                tol = float(getattr(args, 'x_prior_tol', 0.06))
                if abs(cx - expected_cx) > max(8.0, tol * w):
                    continue
            found.append((cx, cy, score, sc))

    found.sort(key=lambda c: c[2], reverse=True)
    unique = []
    for c in found:
        cx, cy, _, sc = c
        h, w = wms.get(sc)[0].shape
        duplicate = False
        for kept in unique:
            kx, ky, _, ks = kept
            kh, kw = wms.get(ks)[0].shape
            if abs(cx - kx) < 0.30 * max(w, kw) and abs(cy - ky) < 0.45 * max(h, kh):
                duplicate = True
                break
        if not duplicate:
            unique.append(c)
    return unique


def group_instances(insts, args):
    """Return all confidently fitted instances, grouped only for weak-match validation."""
    remaining = list(insts)
    groups = []

    # A strong individual fit can stand alone. Nearby same-scale hits join its group.
    while True:
        strong = [i for i in remaining if i['ratio'] <= args.accept]
        if not strong:
            break
        anchor = min(strong, key=lambda i: i['ratio'])
        grp = [i for i in remaining if close(i, anchor)]
        groups.append(grp)
        remaining = [i for i in remaining if i not in grp]

    # A strong copy validates a separated, weaker copy of the same watermark.
    # Keep it even when it is the only weak hit; requiring two weak hits caused
    # pages with just two copies to silently lose the harder-to-see one.
    weak_copies = []
    for inst in remaining:
        if inst['ratio'] > args.follow:
            continue
        for strong_group in groups:
            if not strong_group:
                continue
            anchor = min(strong_group, key=lambda i: i['ratio'])
            if close(inst, anchor, 2.5, 0.12) and abs(inst['cy'] - anchor['cy']) >= 4.0 * 110.0 * min(inst['sc'], anchor['sc']):
                weak_copies.append(inst)
                break
    if weak_copies:
        groups.extend([[i] for i in weak_copies])
        remaining = [i for i in remaining if i not in weak_copies]

    # Keep weaker detections only when another same-column/scale copy repeats far away.
    while remaining:
        grp = pick_group(remaining, args)
        if not grp:
            break
        groups.append(grp)
        remaining = [i for i in remaining if i not in grp]
    return groups


def remove_one(img, wm, args):
    wms = ScaledWM(wm)
    H, W = img.shape[:2]
    s0 = W / args.scale_ref if args.scale_ref else 1.0
    wa, _ = wms.get(s0)
    h, w = wa.shape
    explicit = nominal_pos(args, W, H, w, h, s0)
    if explicit is not None:
        targets = [(explicit[0], explicit[1], s0)]
    else:
        cands = locate_scales(img, wms, args, s0)
        cands = pick_instances(cands) if args.multi else cands[:6]
        targets = []
        for cx, cy, score, sc in cands[:40]:
            hh, ww = wms.get(sc)[0].shape
            targets.append((cx - ww / 2.0, cy - hh / 2.0, sc))
        if not targets:
            return img, ' watermark not found automatically - left unchanged (give --pos or --corner)'

    insts = [i for i in (fit_instance(img, wms, sc, x, y, args)
                          for (x, y, sc) in targets[:12]) if i is not None]
    if not getattr(args, 'fast', False) and explicit is None and len(targets) > 12:
        insts += [i for i in (fit_instance(img, wms, sc, x, y, args)
                              for (x, y, sc) in targets[12:]) if i is not None]

    if explicit is not None:
        groups = [[i] for i in insts]
    else:
        groups = group_instances(insts, args)
    if not groups:
        best = f" (best score {min(i['ratio'] for i in insts):.2f}, needs <= {args.accept})" if insts else ''
        return img, ' watermark not found automatically - left unchanged' + best + \
            '; try --pos/--corner or raise --accept'

    # Each location keeps its own fitted scale and opacity. Periodic fill is done
    # separately per compatible group, then every instance is removed independently.
    if args.multi and explicit is None:
        for grp in list(groups):
            if len(grp) >= 2:
                extra = fill_periodic(img, wms, grp, insts, args)
                if extra:
                    groups.append(extra)
    accepted = []
    for grp in groups:
        for inst in grp:
            if inst not in accepted:
                accepted.append(inst)
    accepted = sorted(accepted, key=lambda i: i['ratio'])[:max(1, args.max_instances)]

    out = img.copy()
    notes = []
    for i in sorted(accepted, key=lambda i: i['cy']):
        apply_instance(out, i, args, wms)
        w_, h_ = wms.get(i['sc'])[0].shape[1], wms.get(i['sc'])[0].shape[0]
        warn = ' WARNING: weak match; check --pos/--corner' if (explicit is not None and i['ratio'] > args.accept) else ''
        notes.append(f"@({i['cx'] - w_ / 2:.1f},{i['cy'] - h_ / 2:.1f}) scale x{i['sc']:.3f} "
                     f"opacity x{i['g']:.2f} score {i['ratio']:.2f}{warn}")
    head = f' {len(accepted)} per-instance model(s) fitted and removed' + \
        (f', {len(insts) - len(accepted)} candidate(s) rejected' if len(insts) > len(accepted) else '') + ':\n    '
    return out, head + '\n    '.join(notes)


def cmd_remove(args):
    wm = read_wm(args.wm)
    os.makedirs(args.output, exist_ok=True)
    for f in list_inputs(args.input):
        img = read_img(f)
        out, note = remove_one(img, wm, args)
        name = os.path.splitext(os.path.basename(f))[0] + '.' + args.format
        write_img(os.path.join(args.output, name), out)
        print(f"{os.path.basename(f)}:{note}")


def cmd_bulk_replace(args):
    """Process and replace one chapter at a time, with per-chapter rollback and resume."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except (AttributeError, OSError):
            pass
    root = os.path.abspath(args.input)
    if not os.path.isdir(root):
        sys.exit(f"Bulk input must be a folder: {root}")
    wm = read_wm(args.wm)
    wm_stat = os.stat(args.wm)
    signature = {
        'root': root,
        'wm': os.path.abspath(args.wm),
        'wm_size': wm_stat.st_size,
        'wm_mtime': wm_stat.st_mtime_ns,
        'corner': args.corner,
        'margin': list(args.margin),
        'scale_ref': args.scale_ref,
        'search': args.search,
        'gain': args.gain,
        'no_align': args.no_align,
        'no_scale_fit': args.no_scale_fit,
        'no_polish': args.no_polish,
        'no_ghost_clean': args.no_ghost_clean,
    }
    # A manifest lets an interrupted run resume at the first unfinished chapter
    # and prevents a completed chapter from being processed a second time.
    state_path = os.path.join(root, '.unwm-bulk-state.json')
    if os.path.exists(state_path):
        with open(state_path, 'r', encoding='utf-8') as f:
            state = json.load(f)
        if state.get('signature') != signature:
            sys.exit(f"Bulk state exists with different settings: {state_path}. Check it before restarting.")
    else:
        state = {'signature': signature, 'completed': []}
        _save_bulk_state(state_path, state)

    def image_files(folder):
        found = []
        for current, dirs, names in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if not d.startswith('.unwm-bulk-'))
            for name in names:
                if name.lower().endswith(EXTS):
                    found.append(os.path.join(current, name))
        return sorted(found, key=lambda f: os.path.relpath(f, folder).casefold())

    groups = []
    root_files = sorted(os.path.join(root, n) for n in os.listdir(root)
                        if os.path.isfile(os.path.join(root, n)) and n.lower().endswith(EXTS))
    if root_files:
        groups.append(('.', root, root_files))
    for name in sorted(os.listdir(root), key=str.casefold):
        folder = os.path.join(root, name)
        if not os.path.isdir(folder) or name.startswith('.unwm-bulk-') or name == '__pycache__':
            continue
        files = image_files(folder)
        if files:
            groups.append((name, folder, files))
    if not groups:
        sys.exit(f"No supported images found under {root}")

    completed = set(state.get('completed', []))
    pending = [(key, folder, files) for key, folder, files in groups if key not in completed]
    print(f"Bulk chapters: {len(groups)} total, {len(pending)} remaining; {sum(len(f) for _, _, f in pending)} pages to process.", flush=True)

    for index, (key, folder, files) in enumerate(pending, 1):
        stage = tempfile.mkdtemp(prefix='.unwm-bulk-', dir=root)
        new_root, old_root = os.path.join(stage, 'new'), os.path.join(stage, 'old')
        print(f"START [{index}/{len(pending)}] {key} ({len(files)} pages)", flush=True)
        try:
            for src in files:
                rel = os.path.relpath(src, folder)
                staged = os.path.join(new_root, rel)
                os.makedirs(os.path.dirname(staged), exist_ok=True)
                out, note = remove_one(read_img(src), wm, args)
                if 'watermark not found' in note:
                    raise RuntimeError(f"Could not fit the watermark at the configured position: {rel}:{note}")
                write_img(staged, out)

            staged_files = [os.path.join(dp, fn)
                            for dp, _, fns in os.walk(new_root) for fn in fns]
            if len(staged_files) != len(files):
                raise RuntimeError(f"Staging verification failed: expected {len(files)} outputs, found {len(staged_files)}")

            committed = []
            try:
                for src in files:
                    rel = os.path.relpath(src, folder)
                    staged = os.path.join(new_root, rel)
                    backup = os.path.join(old_root, rel)
                    os.makedirs(os.path.dirname(backup), exist_ok=True)
                    os.replace(src, backup)
                    committed.append((src, backup))
                    os.replace(staged, src)
                state['completed'] = sorted(completed | {key}, key=str.casefold)
                _save_bulk_state(state_path, state)
            except BaseException:
                rollback_errors = []
                for src, backup in reversed(committed):
                    try:
                        if os.path.exists(backup):
                            os.replace(backup, src)
                    except Exception as e:
                        rollback_errors.append(f"{src}: {e}")
                details = f" Rollback issues: {'; '.join(rollback_errors)}" if rollback_errors else ''
                raise RuntimeError(f"Chapter replacement failed; previous files were restored where possible.{details}")

            completed.add(key)
            try:
                shutil.rmtree(stage)
            except OSError as e:
                print(f"Recovery copies remain at {stage}: {e}", file=sys.stderr)
            print(f"DONE [{index}/{len(pending)}] {key} — {len(files)} pages replaced; names and .webp extensions preserved.", flush=True)
        except BaseException as e:
            print(f"FAILED {key}: {e}. Earlier DONE chapters remain replaced; this chapter's recovery files are at {stage}.", file=sys.stderr, flush=True)
            raise

    print(f"BULK COMPLETE: {len(completed)} chapter folders completed. State retained at {state_path} to prevent accidental reprocessing.", flush=True)


def _save_bulk_state(path, state):
    temp_path = path + '.tmp'
    with open(temp_path, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, path)


# ---------------------------------------------------------------------- inpaint
def cmd_inpaint(args):
    os.makedirs(args.output, exist_ok=True)
    wm = read_wm(args.wm) if args.wm else None
    for f in list_inputs(args.input):
        img = read_img(f)
        H, W = img.shape[:2]
        mask = np.zeros((H, W), np.uint8)
        for r in args.rect or []:
            x, y, w, h = xywh(r)
            mask[max(y, 0):y + h, max(x, 0):x + w] = 255
        if wm is not None:
            wa, _ = wm
            pos = nominal_pos(args, W, H, wa.shape[1], wa.shape[0], 1.0)
            if pos is None:
                cands = locate(img, wa)
                if not cands:
                    print(f"{os.path.basename(f)}: could not locate watermark - give --pos/--corner")
                    continue
                pos = cands[0][:2]
            roi = (0, 0, W, H)
            a, _ = layer(wa, np.zeros(wa.shape + (3,), np.float32), pos[0], pos[1], roi)
            mask[a > 0.02] = 255
        if not mask.any():
            print(f"{os.path.basename(f)}: nothing to inpaint (give --rect or --wm)")
            continue
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.grow + 1,) * 2))
        res = cv2.inpaint(np.clip(img, 0, 255).astype(np.uint8), mask, args.radius,
                          cv2.INPAINT_TELEA if args.method == 'telea' else cv2.INPAINT_NS)
        write_img(os.path.join(args.output, os.path.splitext(os.path.basename(f))[0] + '.' + args.format), res)
        print(f"{os.path.basename(f)}: inpainted {int((mask > 0).sum())} px")


# -------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="Translucent watermark remover for manga/manhwa/manhua pages.")
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('extract-pair', help="build watermark from 2 samples (on white and on black)")
    p.add_argument('--white', required=True)
    p.add_argument('--black', required=True)
    p.add_argument('--out', required=True)
    p.set_defaults(fn=cmd_extract_pair)

    p = sub.add_parser('extract-pages', help="estimate watermark from many pages (same size/position)")
    p.add_argument('--pages', required=True)
    p.add_argument('--box', required=True, help="x,y,w,h area that contains the watermark")
    p.add_argument('--out', required=True)
    p.add_argument('--lo', type=float, default=3, help="percentile used as 'over black' (default 3)")
    p.add_argument('--hi', type=float, default=97, help="percentile used as 'over white' (default 97)")
    p.set_defaults(fn=cmd_extract_pages)

    def position(p):
        p.add_argument('--pos', type=xy, help="watermark top-left, x,y in pixels")
        p.add_argument('--corner', choices=['tl', 'tr', 'bl', 'br'], help="anchor corner (with --margin)")
        p.add_argument('--margin', type=xy, default=(0, 0), help="gap from that corner, x,y")

    p = sub.add_parser('remove', help="remove the watermark from pages")
    p.add_argument('--wm', required=True)
    p.add_argument('--input', required=True, help="image or folder")
    p.add_argument('--output', required=True)
    position(p)
    p.add_argument('--search', type=int, default=4, help="auto-align radius in px (default 4)")
    p.add_argument('--fast', action='store_true', help="skip the slower fallback fit of up to 40 candidates")
    p.add_argument('--scale-ref', type=float, help="optional known source-page width; omit to search watermark scale automatically")
    p.add_argument('--scale-min', type=float, default=0.65, help="minimum automatic watermark scale (default 0.65)")
    p.add_argument('--scale-max', type=float, default=1.4, help="maximum automatic watermark scale (default 1.4)")
    p.add_argument('--auto-scale-tolerance', type=float, default=0.18, help="search +/- this much around the page-width estimate (default 0.18)")
    p.add_argument('--auto-scale-step', type=float, default=0.09, help="automatic scale search step (default 0.09)")
    p.add_argument('--locate-scale', type=float, default=1.0, help="downscale used only for candidate location (default 1.0)")
    p.add_argument('--scale-topk', type=int, default=32, help="candidate positions per scale (default 32)")
    p.add_argument('--no-x-prior', action='store_true', help="disable the expected right-edge watermark position hint")
    p.add_argument('--gain', type=float, default=1.0, help="start opacity multiplier")
    p.add_argument('--opaque', type=float, default=0.92, help="opacity above which pixels are inpainted")
    p.add_argument('--no-align', action='store_true')
    p.add_argument('--no-polish', action='store_true')
    p.add_argument('--no-ghost-clean', action='store_true', help="keep faint leftovers instead of smoothing them")
    p.add_argument('--no-scale-fit', action='store_true', help="don't fine-tune the watermark scale per instance")
    p.add_argument('--alpha-floor', type=float, default=0.10,
                   help="floor used only for candidate detection; removal uses the full watermark alpha")
    p.add_argument('--multi', action='store_true', default=True,
                   help="find all copies of the watermark (enabled by default)")
    p.add_argument('--max-instances', type=int, default=30, help="max copies removed per image")
    p.add_argument('--min-ncc', type=float, default=0.12, help="auto-detect sensitivity (lower = more candidates)")
    p.add_argument('--accept', type=float, default=1.1,
                   help="the best auto-detected candidate must score below this (default 1.1)")
    p.add_argument('--fill', type=float, default=1.35,
                   help="copies predicted from the repeat interval must score below this")
    p.add_argument('--follow', type=float, default=1.6,
                   help="other agreeing copies must score below this (default 1.6)")
    p.add_argument('--format', default='png', choices=['png', 'jpg', 'webp'])
    p.set_defaults(fn=cmd_remove)

    p = sub.add_parser('bulk-replace', help="recursively remove a corner watermark and replace files in place")
    p.add_argument('--wm', required=True, help="transparent RGBA watermark sample")
    p.add_argument('--input', required=True, help="root folder containing chapter subfolders")
    position(p)
    p.set_defaults(corner='br', margin=(0.0, 17.0))
    p.add_argument('--scale-ref', type=float,
                   help="optional source-page width for scaling the sample; omit for 1:1 pixels")
    p.add_argument('--search', type=int, default=2,
                   help="local alignment radius in pixels (default 2 for the known corner)")
    p.add_argument('--gain', type=float, default=1.0)
    p.add_argument('--opaque', type=float, default=0.92)
    p.add_argument('--no-align', action='store_true')
    p.add_argument('--no-polish', action='store_true')
    p.add_argument('--no-ghost-clean', action='store_true')
    p.add_argument('--fit-scale', dest='no_scale_fit', action='store_false',
                   help="allow per-page scale tuning; default keeps the sample's 1:1 size")
    p.set_defaults(no_scale_fit=True, multi=True, max_instances=30,
                   accept=1.1, follow=1.6, fill=1.35, fast=True)
    p.set_defaults(fn=cmd_bulk_replace)

    p = sub.add_parser('inpaint', help="fill-in removal for opaque watermarks / logos")
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--rect', action='append', help="x,y,w,h (repeatable)")
    p.add_argument('--wm', help="use this watermark's shape as the mask")
    position(p)
    p.add_argument('--grow', type=int, default=2, help="expand mask by N px (default 2)")
    p.add_argument('--radius', type=int, default=5)
    p.add_argument('--method', choices=['telea', 'ns'], default='telea')
    p.add_argument('--format', default='png', choices=['png', 'jpg', 'webp'])
    p.set_defaults(fn=cmd_inpaint)

    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
