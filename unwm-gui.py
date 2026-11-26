"""
unwm-gui.py - local web studio for unwm-auto.py.

A small, dependency-free HTTP server (Python stdlib) that serves a single-page
GUI and drives the unwm-auto engine in the background:

  * browse a chapter root and preview any page before/after removal
  * fit every watermark copy per page (same engine as `unwm-auto.py remove`)
  * BULK, IN PLACE: each chapter folder is staged in a temp dir and only then
    swapped over the originals, with rollback if anything fails. File names and
    extensions are preserved; optional timestamped backups.

Run:  python unwm-gui.py [--port 8765] [--no-browser] [--root DIR]
"""

import argparse
import base64
import importlib.util
import json
import os
import re
import shutil
import string
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_PATH = os.path.join(HERE, 'unwm-auto.py')
GUI_PATH = os.path.join(HERE, 'gui', 'index.html')
MAX_BODY = 64 * 1024 * 1024
CORNERS = ('tl', 'tr', 'bl', 'br', 'auto')


def load_engine():
    if not os.path.exists(ENGINE_PATH):
        sys.exit(f"Cannot find {ENGINE_PATH}")
    spec = importlib.util.spec_from_file_location('unwm_auto', ENGINE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ENGINE = load_engine()
JOBS = {}
JOBS_LOCK = threading.Lock()
THUMBS = {}
THUMBS_LOCK = threading.Lock()


# --------------------------------------------------------------------- helpers
def is_image(name):
    return name.lower().endswith(ENGINE.EXTS)


def as_floats(value, n, default):
    try:
        vals = [float(v) for v in value]
        if len(vals) == n:
            return tuple(vals)
    except (TypeError, ValueError):
        pass
    return default


def make_args(o):
    """Map GUI options onto the argparse.Namespace unwm-auto expects."""
    o = o or {}
    a = argparse.Namespace()
    pos = o.get('pos')
    a.pos = None
    if isinstance(pos, (list, tuple)) and len(pos) == 2:
        try:
            px, py = float(pos[0]), float(pos[1])
            a.pos = (px, py)
        except (TypeError, ValueError):
            a.pos = None
    corner = o.get('corner') or 'br'
    if corner not in CORNERS:
        corner = 'br'
    a.corner = None if (a.pos or corner == 'auto') else corner
    a.margin = as_floats(o.get('margin') or (0, 17), 2, (0.0, 17.0))
    try:
        a.scale_ref = float(o['scale_ref']) if o.get('scale_ref') else None
    except (TypeError, ValueError):
        a.scale_ref = None
    a.search = max(0, int(o.get('search', 2)))
    a.gain = max(0.1, min(3.0, float(o.get('gain', 1.0))))
    a.opaque = max(0.0, min(0.999, float(o.get('opaque', 0.92))))
    a.alpha_floor = max(0.0, min(0.9, float(o.get('alpha_floor', 0.10))))
    a.max_instances = max(1, int(o.get('max_instances', 30)))
    a.min_ncc = max(0.0, min(0.99, float(o.get('min_ncc', 0.12))))
    a.accept = max(0.1, float(o.get('accept', 1.25)))
    a.fill = max(0.1, float(o.get('fill', 1.35)))
    a.follow = max(0.1, float(o.get('follow', 1.6)))
    a.no_align = bool(o.get('no_align'))
    a.no_polish = bool(o.get('no_polish'))
    a.no_ghost_clean = bool(o.get('no_ghost_clean'))
    a.no_scale_fit = bool(o.get('no_scale_fit'))
    a.fast = bool(o.get('fast', True))
    a.multi = True
    a.scale_min = 0.65
    a.scale_max = 1.4
    a.auto_scale_tolerance = 0.18
    a.auto_scale_step = 0.09
    a.locate_scale = 1.0
    a.scale_topk = 32
    a.fit_scale_span = 0.30
    a.scale_hint_span = 0.08        # the width control is a hint: search +/-8% around it
    a.x_prior_tol = 0.30          # watermark may be inset from the edge, not flush
    a.no_x_prior = False
    a.format = 'png'
    return a


def apply_wm_hint(args, wm, opts):
    """Auto-detection normally assumes a watermark ~34% of the page width. The GUI's
    size control is a much better prior: scale_ref is the image width at which the
    watermark is 1:1, so a width fraction maps to wm_width / fraction."""
    if args.scale_ref:
        return
    try:
        frac = float((opts or {}).get('wm_hint') or 0)
    except (TypeError, ValueError):
        return
    if 0.005 <= frac <= 1.0:
        args.scale_ref = max(2.0, wm[0].shape[1] / frac)


def apply_rect(img, wm, args, opts):
    """Explicit placement: the GUI sends the watermark box as fractions of the page.
    The watermark is resized to that exact box (width and height independently) and
    fitted there without scale drift, so the drawn rectangle is what gets removed."""
    if (opts or {}).get('corner') == 'auto':
        return wm, args
    rect = (opts or {}).get('rect')
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        return wm, args
    try:
        rx, ry, rw, rh = (float(v) for v in rect)
    except (TypeError, ValueError):
        return wm, args
    H, W = img.shape[:2]
    w = max(2, min(W, round(rw * W)))
    h = max(2, min(H, round(rh * H)))
    x = min(max(0.0, rx * W), W - w)
    y = min(max(0.0, ry * H), H - h)
    a, aw = wm
    if (w, h) != (a.shape[1], a.shape[0]):
        itp = cv2.INTER_AREA if w <= a.shape[1] else cv2.INTER_CUBIC
        a = cv2.resize(a, (w, h), interpolation=itp)
        aw = cv2.resize(aw, (w, h), interpolation=itp)
    page_args = argparse.Namespace(**vars(args))
    page_args.pos = (float(x), float(y))
    page_args.corner = None
    page_args.scale_ref = None
    page_args.no_scale_fit = True
    return (a, aw), page_args


AUTO_WIDTH_RETRIES = (1.25, 0.8, 1.6, 0.65)


FIT_RE = re.compile(r'@\((-?[\d.]+),(-?[\d.]+)\) scale x([\d.]+)')


def fit_from_note(note, wm, img):
    """Page-fraction layout of the first removed instance, for reuse on later pages."""
    m = FIT_RE.search(note or '')
    if not m:
        return None
    fx, fy, sc = (float(v) for v in m.groups())
    H, W = img.shape[:2]
    return {'x': max(0.0, fx) / W, 'y': max(0.0, fy) / H,
            'w': wm[0].shape[1] * sc / W, 'h': wm[0].shape[0] * sc / H}


def remove_with_layout(img, wm, args, fit):
    """Reuse a layout fitted on an earlier page. It is only applied when this page
    independently validates at that spot, so a page with a different watermark is
    still left alone instead of being damaged."""
    rect = [fit['x'], fit['y'], fit['w'], fit['h']]
    page_wm, page_args = apply_rect(img, wm, args, {'corner': 'custom', 'rect': rect})
    page_args.no_scale_fit = False
    page_args.fit_scale_span = 0.20
    page_args.search = int(min(6, max(3, int(getattr(args, 'search', 2)))))
    wms = ENGINE.ScaledWM(page_wm)
    px, py = (int(round(v)) for v in page_args.pos)
    inst = ENGINE.fit_instance(img, wms, 1.0, px, py, page_args)
    if inst is None or inst['ratio'] > args.accept:
        return None, None, None
    out = img.copy()
    ENGINE.apply_instance(out, inst, page_args, wms)
    w_, h_ = wms.get(inst['sc'])[0].shape[1], wms.get(inst['sc'])[0].shape[0]
    note = (' 1 per-instance model(s) fitted and removed (layout reused from a previous page):\n'
            f"    @({inst['cx'] - w_ / 2:.1f},{inst['cy'] - h_ / 2:.1f}) scale x{inst['sc']:.3f} "
            f"opacity x{inst['g']:.2f} score {inst['ratio']:.2f}")
    page_fit = {'x': (inst['cx'] - w_ / 2) / img.shape[1],
                'y': (inst['cy'] - h_ / 2) / img.shape[0],
                'w': w_ / img.shape[1], 'h': h_ / img.shape[0]}
    return out, note, page_fit


def remove_page(img, wm, args, opts, last_fit=None):
    """remove_one, plus automatic fallback retries when AUTO detection misses:
    1) reuse last_fit if available,
    2) drop the right-edge x prior (no_x_prior=True) so centered/left watermarks work,
    3) retry alternative width scales with full-page search."""
    out, note = ENGINE.remove_one(img, wm, args)
    if ('watermark not found' not in note or args.pos is not None
            or getattr(args, 'corner', None) is not None):
        return out, note
    if last_fit:
        reused, reuse_note, _ = remove_with_layout(img, wm, args, last_fit)
        if reuse_note:
            return reused, reuse_note
    if not getattr(args, 'no_x_prior', False):
        full_args = argparse.Namespace(**vars(args))
        full_args.no_x_prior = True
        t_out, t_note = ENGINE.remove_one(img, wm, full_args)
        if 'watermark not found' not in t_note:
            lines = t_note.splitlines()
            if lines:
                lines[0] += ' (auto full-page search)'
            return t_out, '\n'.join(lines)
    if args.scale_ref:
        base = args.scale_ref
        for factor in (1.25, 0.8, 1.6, 0.65, 2.0, 0.5):
            trial = argparse.Namespace(**vars(args))
            trial.scale_ref = base / factor          # larger width hint -> larger template
            trial.no_x_prior = True
            t_out, t_note = ENGINE.remove_one(img, wm, trial)
            if 'watermark not found' in t_note:
                continue
            lines = t_note.splitlines()
            if lines:
                lines[0] += f' (auto-retry at {factor:g}x width, full-page)'
            return t_out, '\n'.join(lines)
    return out, note


def data_url(img, max_w=1500, quality=92):
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, max(1, round(h * max_w / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', np.clip(np.rint(img), 0, 255).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError('Could not encode the preview image.')
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()


def thumb_bytes(path, width=260):
    st = os.stat(path)
    key = (path, st.st_mtime_ns, width)
    with THUMBS_LOCK:
        hit = THUMBS.get(key)
    if hit:
        return hit
    img = ENGINE.read_img(path)
    h, w = img.shape[:2]
    nw = max(16, min(width, w))
    nh = max(1, round(h * nw / w))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', np.clip(np.rint(small), 0, 255).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise RuntimeError('Could not render a thumbnail.')
    data = buf.tobytes()
    with THUMBS_LOCK:
        if len(THUMBS) > 600:
            THUMBS.clear()
        THUMBS[key] = data
    return data


def natural_key(text):
    """Sort key that orders 2화 before 10화 and 2.png before 10.png."""
    return [int(part) if part.isdigit() else part.casefold()
            for part in re.split(r'(\d+)', str(text))]


def groups_for(root):
    """Chapter folders under root, each with a recursive list of page files."""
    def images_in(folder):
        found = []
        for current, dirs, names in os.walk(folder):
            dirs[:] = sorted((d for d in dirs if not d.startswith('.unwm-')), key=natural_key)
            for name in names:
                if is_image(name):
                    found.append(os.path.join(current, name))
        return sorted(found, key=lambda f: natural_key(os.path.relpath(f, folder)))

    groups = []
    root_files = sorted(
        (os.path.join(root, n) for n in os.listdir(root)
         if os.path.isfile(os.path.join(root, n)) and is_image(n)), key=natural_key)
    if root_files:
        groups.append(('(root)', root, root_files))
    for name in sorted(os.listdir(root), key=natural_key):
        folder = os.path.join(root, name)
        if (not os.path.isdir(folder) or name.startswith('.unwm-')
                or name.startswith('_unwm_') or name == '__pycache__'):
            continue
        files = images_in(folder)
        if files:
            groups.append((name, folder, files))
    return groups


def fs_listing(path):
    if not path:
        entries = []
        home = os.path.expanduser('~')
        if os.name == 'nt':
            for letter in string.ascii_uppercase:
                drive = f'{letter}:\\'
                if os.path.isdir(drive):
                    entries.append({'name': drive, 'path': drive, 'images': 0})
        else:
            for mount in ('/', home):
                if os.path.isdir(mount):
                    entries.append({'name': mount, 'path': mount, 'images': 0})
        return {'path': '', 'parent': None, 'dirs': entries, 'images': [],
                'root': True, 'home': home, 'cwd': HERE}

    full = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(full):
        raise ValueError(f'Not a folder: {full}')

    dirs, images, truncated = [], [], False
    try:
        names = sorted(os.listdir(full), key=natural_key)
    except OSError as exc:
        raise ValueError(f'Cannot read {full}: {exc}')

    for name in names:
        if name.startswith('.'):
            continue
        fp = os.path.join(full, name)
        if os.path.isdir(fp):
            if len(dirs) >= 500:
                truncated = True
                break
            try:
                count = sum(1 for n in os.listdir(fp) if is_image(n))
            except OSError:
                count = 0
            dirs.append({'name': name, 'path': fp, 'images': count})
        elif is_image(name):
            if len(images) >= 500:
                truncated = True
                continue
            try:
                size = os.path.getsize(fp)
            except OSError:
                size = 0
            images.append({'name': name, 'path': fp, 'size': size})

    parent = os.path.dirname(full.rstrip('\\/')) or None
    return {'path': full, 'parent': parent, 'dirs': dirs, 'images': images,
            'root': False, 'truncated': truncated}


# ------------------------------------------------------------------------ jobs
class Cancelled(Exception):
    pass


class BulkJob:
    """Stage a chapter, then swap files over the originals (with rollback),
    or save selected pages into an output folder preserving chapter paths."""

    def __init__(self, root, wm_path, opts, keep_backup, mode='run', chapters=None,
                 pages=None, output=None):
        self.id = uuid.uuid4().hex[:12]
        self.root = root
        self.chapters = set(chapters) if chapters else None
        self.pages = [str(p) for p in pages] if pages else None
        self.output = os.path.abspath(os.path.expanduser(output)) if output else None
        self.wm_path = wm_path
        self.opts = opts
        self.keep_backup = keep_backup
        self.mode = mode
        self.results = []
        self.last_fit = None
        self.lock = threading.Lock()
        self.events = []
        self.status = 'running'
        self.total = 0
        self.done = 0
        self.failed = 0
        self.chapters_done = 0
        self.chapters_total = 0
        self.current = ''
        self.cancel_flag = False
        self.started = time.time()
        stamp = time.strftime('%Y%m%d-%H%M%S')
        self.backup_root = os.path.join(root, '.unwm-backups', stamp)

    def log(self, msg, level='info'):
        with self.lock:
            self.events.append({'t': round(time.time() - self.started, 2),
                                'level': level, 'msg': msg})

    def snapshot(self):
        with self.lock:
            return {'id': self.id, 'status': self.status, 'total': self.total,
                    'done': self.done, 'failed': self.failed,
                    'chaptersDone': self.chapters_done,
                    'chaptersTotal': self.chapters_total,
                    'current': self.current, 'events': list(self.events),
                    'cancelled': self.cancel_flag, 'mode': self.mode,
                    'results': list(self.results),
                    'output': self.output,
                    'elapsed': round(time.time() - self.started, 1)}

    def cancel(self):
        self.cancel_flag = True
        self.log('Cancel requested — finishing the current page first.', 'warn')

    def run(self):
        try:
            self.log(f'Reading watermark: {os.path.basename(self.wm_path)}')
            wm = ENGINE.read_wm(self.wm_path)
            args = make_args(self.opts)
            apply_wm_hint(args, wm, self.opts)
            groups = groups_for(self.root)
            if self.chapters is not None:
                groups = [g for g in groups if g[0] in self.chapters]
                if not groups:
                    raise RuntimeError('None of the selected chapters have images.')
            if self.pages is not None:
                # Selected pages may come from several folders (even outside root), so
                # group them by the folder they actually live in instead of filtering root.
                by_folder = {}
                seen = set()
                for path in sorted(self.pages, key=natural_key):
                    full = os.path.abspath(path)
                    norm = os.path.normcase(full)
                    if norm in seen or not (os.path.isfile(full) and is_image(full)):
                        continue
                    seen.add(norm)
                    by_folder.setdefault(os.path.dirname(full), []).append(full)
                if not by_folder:
                    raise RuntimeError('None of the selected pages were found on disk.')
                groups = []
                taken = set()
                for folder in sorted(by_folder, key=natural_key):
                    rel = os.path.relpath(folder, self.root)
                    inside = rel != '..' and not rel.startswith('..' + os.sep) and not os.path.isabs(rel)
                    if inside and rel == '.':
                        key = '(root)'
                    elif inside:
                        key = rel.replace('\\', '/')
                    else:
                        key = os.path.basename(folder.rstrip('\\/')) or folder
                        if key in taken:
                            key = folder
                    taken.add(key)
                    groups.append((key, folder, by_folder[folder]))
            self.total = sum(len(files) for _, _, files in groups)
            self.chapters_total = len(groups)
            if not self.total:
                raise RuntimeError(f'No supported images found under {self.root}')
            scanning = self.mode == 'scan'
            mode_desc = ('scanning detection only (no files written).' if scanning
                         else (f'saving to {self.output}.' if self.output else 'replacing in place.'))
            self.log(f'{self.chapters_total} folder(s), {self.total} page(s) — {mode_desc}', 'ok')
            for index, (key, folder, files) in enumerate(groups, 1):
                if self.cancel_flag:
                    raise Cancelled()
                if scanning:
                    self.scan_group(wm, args, index, key, folder, files)
                else:
                    self.process_group(wm, args, index, key, folder, files)
            with self.lock:
                self.status = 'cancelled' if self.cancel_flag else 'done'
            if self.status == 'cancelled':
                verb = 'scanned' if scanning else ('saved' if self.output else 'replaced')
                self.log(f'Cancelled — {self.done} page(s) were already {verb}.', 'warn')
            elif scanning:
                misses = sum(1 for r in self.results if r['weak'])
                self.log(f'Scan complete — {len(self.results)} page(s), {misses} need attention.',
                         'warn' if misses else 'ok')
            else:
                changed = self.done - self.failed
                verb = f'saved to {self.output}' if self.output else 'replaced in place'
                level = 'ok' if changed > 0 else 'warn'
                extra = (f', {self.failed} left unchanged (watermark not detected — try Corner/Custom box or adjust Accept).'
                         if self.failed else '.')
                self.log(f'Complete — {changed} page(s) {verb}{extra}', level)
        except Cancelled:
            with self.lock:
                self.status = 'cancelled'
            self.log(f'Cancelled — {self.done} page(s) were processed before cancelling.', 'warn')
        except BaseException as exc:
            with self.lock:
                self.status = 'failed'
            self.log(f'{exc}', 'error')
            traceback.print_exc()

    def scan_group(self, wm, args, index, key, folder, files):
        """Run detection on every page of a chapter without touching the files."""
        with self.lock:
            self.current = key
        self.log(f'[{index}/{self.chapters_total}] {key} — {len(files)} page(s)', 'chapter')
        misses = 0
        for src in files:
            if self.cancel_flag:
                raise Cancelled()
            rel = os.path.relpath(src, folder)
            started = time.time()
            entry = {'chapter': key, 'file': rel, 'path': src, 'ms': 0,
                     'score': None, 'weak': False, 'note': '', 'error': ''}
            try:
                img = ENGINE.read_img(src)
                page_wm, page_args = apply_rect(img, wm, args, self.opts)
                _, note = remove_page(img, page_wm, page_args, self.opts, self.last_fit)
                if 'watermark not found' not in note and self.opts.get('corner') == 'auto':
                    self.last_fit = fit_from_note(note, page_wm, img) or self.last_fit
                scores = [float(m) for m in re.findall(r'score ([0-9.]+)', note)]
                entry['score'] = min(scores) if scores else None
                entry['weak'] = 'watermark not found' in note
                lines = [ln.strip() for ln in note.strip().splitlines() if ln.strip()]
                entry['note'] = lines[0] if lines else ('no watermark found' if entry['weak'] else 'ok')
            except SystemExit as exc:
                entry['error'] = str(exc)
                entry['weak'] = True
                entry['note'] = str(exc)
            except BaseException as exc:
                entry['error'] = f'{exc.__class__.__name__}: {exc}'
                entry['weak'] = True
                entry['note'] = entry['error']
            entry['ms'] = int((time.time() - started) * 1000)
            misses += 1 if entry['weak'] else 0
            with self.lock:
                self.results.append(entry)
                self.done += 1
                self.failed += 1 if entry['weak'] else 0
        with self.lock:
            self.chapters_done += 1
        self.log(f'{len(files) - misses}/{len(files)} page(s) fitted', 'ok' if not misses else 'warn')

    def process_group(self, wm, args, index, key, folder, files):
        with self.lock:
            self.current = key
        self.log(f'[{index}/{self.chapters_total}] {key} — {len(files)} page(s)', 'chapter')
        if self.output:
            self._run_output_group(wm, args, index, key, folder, files)
        else:
            self._run_inplace_group(wm, args, index, key, folder, files)

    def _run_inplace_group(self, wm, args, index, key, folder, files):
        stage = tempfile.mkdtemp(prefix='.unwm-gui-', dir=self.root)
        new_root = os.path.join(stage, 'new')
        old_root = os.path.join(stage, 'old')
        staged_ok = []
        try:
            for src in files:
                if self.cancel_flag:
                    raise Cancelled()
                rel = os.path.relpath(src, folder)
                staged = os.path.join(new_root, rel)
                os.makedirs(os.path.dirname(staged), exist_ok=True)
                try:
                    img = ENGINE.read_img(src)
                    page_wm, page_args = apply_rect(img, wm, args, self.opts)
                    out, note = remove_page(img, page_wm, page_args, self.opts, self.last_fit)
                except SystemExit as exc:
                    raise RuntimeError(str(exc))
                if 'watermark not found' in note:
                    with self.lock:
                        self.done += 1
                        self.failed += 1
                    self.log(f'left unchanged: {rel} — {note.strip()}', 'warn')
                    continue
                ENGINE.write_img(staged, out)
                if self.opts.get('corner') == 'auto':
                    self.last_fit = fit_from_note(note, page_wm, img) or self.last_fit
                staged_ok.append((src, staged, rel))
                with self.lock:
                    self.done += 1

            if not staged_ok:
                self.log(f'{key}: nothing was changed in this folder.', 'warn')
                return

            committed = []
            try:
                for src, staged, rel in staged_ok:
                    backup = os.path.join(old_root, rel)
                    os.makedirs(os.path.dirname(backup), exist_ok=True)
                    os.replace(src, backup)
                    committed.append((src, backup))
                    os.replace(staged, src)
            except BaseException:
                rollback_errors = []
                for src, backup in reversed(committed):
                    try:
                        if os.path.exists(backup):
                            os.replace(backup, src)
                    except OSError as exc:
                        rollback_errors.append(f'{src}: {exc}')
                detail = f" Rollback issues: {'; '.join(rollback_errors)}" if rollback_errors else ''
                raise RuntimeError(f'Chapter swap failed; originals restored where possible.{detail}')

            if self.keep_backup:
                safe = 'root' if key == '(root)' else re.sub(r'[\\/:*?"<>|]+', '_', key).strip('.') or 'pages'
                dest = os.path.join(self.backup_root, safe)
                shutil.copytree(old_root, dest, dirs_exist_ok=True)
                self.log(f'backup: {dest}')

            with self.lock:
                self.chapters_done += 1
            self.log(f'{len(staged_ok)} page(s) replaced in place', 'ok')
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def _run_output_group(self, wm, args, index, key, folder, files):
        os.makedirs(self.output, exist_ok=True)
        wrote = 0
        for src in files:
            if self.cancel_flag:
                raise Cancelled()
            rel = os.path.relpath(src, self.root)
            if rel == '..' or rel.startswith('..' + os.sep) or os.path.isabs(rel):
                rel = os.path.join(key if key != '(root)' else 'pages', os.path.relpath(src, folder))
            dest = os.path.join(self.output, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            try:
                img = ENGINE.read_img(src)
                page_wm, page_args = apply_rect(img, wm, args, self.opts)
                out, note = remove_page(img, page_wm, page_args, self.opts, self.last_fit)
            except SystemExit as exc:
                raise RuntimeError(str(exc))
            if 'watermark not found' in note:
                with self.lock:
                    self.done += 1
                    self.failed += 1
                self.log(f'left unchanged: {rel} — {note.strip()}', 'warn')
                continue
            ENGINE.write_img(dest, out)
            wrote += 1
            if self.opts.get('corner') == 'auto':
                self.last_fit = fit_from_note(note, page_wm, img) or self.last_fit
            with self.lock:
                self.done += 1
        if wrote:
            with self.lock:
                self.chapters_done += 1
            self.log(f'{wrote} page(s) saved to {self.output}', 'ok')
        else:
            self.log(f'{key}: nothing was saved (watermark not found).', 'warn')


def render_preview(payload):
    wm_path = payload.get('wm') or ''
    img_path = payload.get('image') or ''
    if not wm_path or not os.path.isfile(wm_path):
        raise ValueError('Pick a watermark PNG first.')
    if not img_path or not os.path.isfile(img_path):
        raise ValueError('Pick a page to preview.')
    opts = payload.get('opts') or {}
    args = make_args(opts)
    started = time.time()
    wm = ENGINE.read_wm(wm_path)
    apply_wm_hint(args, wm, opts)
    original = ENGINE.read_img(img_path)
    wm, args = apply_rect(original, wm, args, opts)
    out, note = remove_page(original, wm, args, opts)
    fit = None
    if (opts or {}).get('corner') == 'auto':
        m = re.search(r'@\((-?[\d.]+),(-?[\d.]+)\) scale x([\d.]+)', note)
        if m:
            fx, fy, sc = (float(v) for v in m.groups())
            fw, fh = wm[0].shape[1] * sc, wm[0].shape[0] * sc
            H, W = original.shape[:2]
            fit = {'x': max(0.0, fx) / W, 'y': max(0.0, fy) / H,
                   'w': fw / W, 'h': fh / H}
    return {'before': data_url(original), 'after': data_url(out), 'note': note, 'fit': fit,
            'ms': int((time.time() - started) * 1000),
            'weak': 'watermark not found' in note}


# ---------------------------------------------------------------------- server
class Handler(BaseHTTPRequestHandler):
    server_version = 'unwm-gui/1.0'
    prefill_root = ''

    def log_message(self, *args):
        pass

    # -- plumbing
    def send_payload(self, code, body, ctype='application/json', extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode('utf-8')
        elif isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        length = int(self.headers.get('Content-Length') or 0)
        if length <= 0:
            return {}
        if length > MAX_BODY:
            raise ValueError('Request too large.')
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError('Invalid JSON body.')

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path in ('/', '/index.html'):
                if not os.path.exists(GUI_PATH):
                    raise ValueError(f'GUI file missing: {GUI_PATH}')
                with open(GUI_PATH, 'r', encoding='utf-8') as fh:
                    self.send_payload(200, fh.read(), 'text/html; charset=utf-8')
                return
            if parsed.path == '/favicon.ico':
                self.send_payload(204, b'', 'image/x-icon')
                return
            if parsed.path == '/api/config':
                self.send_payload(200, {'cwd': os.getcwd(), 'home': os.path.expanduser('~'),
                                        'here': HERE, 'root': self.prefill_root,
                                        'defaultWm': self.default_wm(),
                                        'engine': os.path.basename(ENGINE_PATH)})
                return
            if parsed.path == '/api/fs':
                path = (query.get('path') or [''])[0]
                self.send_payload(200, fs_listing(path))
                return
            if parsed.path == '/api/scan':
                root = (query.get('path') or [''])[0]
                root = os.path.abspath(os.path.expanduser(root))
                if not os.path.isdir(root):
                    raise ValueError(f'Not a folder: {root}')
                groups = groups_for(root)
                self.send_payload(200, {
                    'chapters': len(groups),
                    'pages': sum(len(f) for _, _, f in groups),
                    'groups': [{
                        'key': key,
                        'path': folder,
                        'pages': len(files),
                        'files': [
                            {'name': os.path.relpath(fp, folder).replace('\\', '/'), 'path': fp}
                            for fp in files
                        ]
                    } for key, folder, files in groups]
                })
                return
            if parsed.path == '/api/raw':
                path = (query.get('path') or [''])[0]
                path = os.path.abspath(os.path.expanduser(path))
                if not os.path.isfile(path) or not is_image(path):
                    raise ValueError('Not an image file.')
                ext = os.path.splitext(path)[1].lower()
                ctype = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
                         '.webp': 'image/webp', '.bmp': 'image/bmp',
                         '.tif': 'image/tiff', '.tiff': 'image/tiff'}.get(ext, 'application/octet-stream')
                with open(path, 'rb') as fh:
                    self.send_payload(200, fh.read(), ctype)
                return
            if parsed.path == '/api/thumb':
                path = (query.get('path') or [''])[0]
                width = int((query.get('w') or ['260'])[0])
                path = os.path.abspath(os.path.expanduser(path))
                if not os.path.isfile(path) or not is_image(path):
                    raise ValueError('Not an image file.')
                self.send_payload(200, thumb_bytes(path, max(32, min(1200, width))),
                                  'image/jpeg')
                return
            if parsed.path == '/api/job':
                job_id = (query.get('id') or [''])[0]
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                if job is None:
                    raise ValueError('Unknown job.')
                self.send_payload(200, job.snapshot())
                return
            self.send_payload(404, {'error': 'Not found.'})
        except ValueError as exc:
            self.send_payload(400, {'error': str(exc)})
        except BaseException as exc:
            traceback.print_exc()
            self.send_payload(500, {'error': f'{exc.__class__.__name__}: {exc}'})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        try:
            if parsed.path == '/api/preview':
                self.send_payload(200, render_preview(self.read_json()))
                return
            if parsed.path == '/api/upload-wm':
                name = self.headers.get('X-Filename') or 'watermark.png'
                name = os.path.basename(urllib.parse.unquote(name)).replace(' ', '_')
                if not name.lower().endswith('.png'):
                    name = os.path.splitext(name)[0] + '.png'
                length = int(self.headers.get('Content-Length') or 0)
                if length <= 0:
                    raise ValueError('Empty upload.')
                if length > MAX_BODY:
                    raise ValueError('Upload too large.')
                raw = self.rfile.read(length)
                wm_dir = os.path.join(HERE, 'wm')
                os.makedirs(wm_dir, exist_ok=True)
                dest = os.path.join(wm_dir, 'gui-' + name)
                with open(dest, 'wb') as fh:
                    fh.write(raw)
                ENGINE.read_wm(dest)  # validates RGBA PNG
                self.send_payload(200, {'path': dest, 'name': os.path.basename(dest)})
                return
            if parsed.path == '/api/run':
                body = self.read_json()
                root = os.path.abspath(os.path.expanduser(body.get('root') or ''))
                wm_path = os.path.abspath(os.path.expanduser(body.get('wm') or ''))
                if not os.path.isdir(root):
                    raise ValueError(f'Not a folder: {root}')
                if not os.path.isfile(wm_path):
                    raise ValueError('Pick a watermark PNG first.')
                if not is_image(wm_path):
                    raise ValueError('Watermark must be a PNG.')
                with JOBS_LOCK:
                    if any(j.status == 'running' for j in JOBS.values()):
                        raise ValueError('A run is already in progress.')
                mode = body.get('mode') if body.get('mode') in ('run', 'scan') else 'run'
                pages = body.get('pages')
                pages = [str(p) for p in pages] if isinstance(pages, list) and pages else None
                output = (body.get('output') or '').strip() or None
                picked = body.get('chapters')
                picked = [str(c) for c in picked] if isinstance(picked, list) else None
                job = BulkJob(root, wm_path, body.get('opts') or {},
                              bool(body.get('keepBackup')), mode,
                              chapters=None if pages else picked,
                              pages=pages, output=output)
                with JOBS_LOCK:
                    JOBS[job.id] = job
                threading.Thread(target=job.run, daemon=True).start()
                self.send_payload(200, {'id': job.id})
                return
            if parsed.path == '/api/cancel':
                body = self.read_json()
                with JOBS_LOCK:
                    job = JOBS.get(body.get('id'))
                if job is None:
                    raise ValueError('Unknown job.')
                job.cancel()
                self.send_payload(200, {'ok': True})
                return
            self.send_payload(404, {'error': 'Not found.'})
        except ValueError as exc:
            self.send_payload(400, {'error': str(exc)})
        except SystemExit as exc:
            self.send_payload(400, {'error': str(exc)})
        except BaseException as exc:
            traceback.print_exc()
            self.send_payload(500, {'error': f'{exc.__class__.__name__}: {exc}'})

    @staticmethod
    def default_wm():
        wm_dir = os.path.join(HERE, 'wm')
        if not os.path.isdir(wm_dir):
            return ''
        pngs = sorted((f for f in os.listdir(wm_dir) if f.lower().endswith('.png')),
                      key=lambda f: os.path.getmtime(os.path.join(wm_dir, f)), reverse=True)
        return os.path.join(wm_dir, pngs[0]) if pngs else ''


def main():
    try:  # cp1252 consoles must not crash on non-ASCII folder names
        sys.stdout.reconfigure(errors='replace')
        sys.stderr.reconfigure(errors='replace')
    except (AttributeError, OSError):
        pass
    ap = argparse.ArgumentParser(description='Local web studio for unwm-auto.')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--root', help='folder to prefill in the UI')
    args = ap.parse_args()

    server = None
    port = args.port
    for candidate in range(args.port, args.port + 25):
        try:
            server = ThreadingHTTPServer((args.host, candidate), Handler)
            port = candidate
            break
        except OSError:
            continue
    if server is None:
        sys.exit(f'No free port in {args.port}..{args.port + 24}')

    url = f'http://{args.host}:{port}/'
    print(f'unwm studio running at {url}  (Ctrl+C to stop)')
    if args.root:
        Handler.prefill_root = os.path.abspath(os.path.expanduser(args.root))
        print(f'prefill root: {Handler.prefill_root}')
    if not args.no_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nstopped.')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()