#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ReliefCNC – wandelt Fotos und Grafiken in ein Relief um und exportiert
es als STL oder als LinuxCNC-G-Code (3 Achsen) mit Schrupp- und
Schlichtbearbeitung (X, Y oder kreuzweise).

Abhängigkeiten: python3, python3-gi (GTK 3), python3-gi-cairo,
                python3-numpy, python3-pil, optional python3-scipy (schneller)

Konventionen:
  * Helle Bildpunkte = hoch, dunkle = tief (umkehrbar).
  * Interne Z-Werte: Werkstückoberfläche = 0, Relieftiefe = -Tiefe.
  * Nullpunkt XY unten links oder in der Bildmitte.
"""

import json
import math
import os
import sys
import threading
import time

import numpy as np
from PIL import Image

try:
    from scipy import ndimage as ndi
except Exception:          # scipy ist optional
    ndi = None

import gi
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Gtk, Gdk, GLib, GdkPixbuf   # noqa: E402
import cairo                                           # noqa: E402

APP_NAME = "ReliefCNC"
CONFIG_FILE = os.path.join(os.path.expanduser("~"), ".config", "relief-cnc",
                           "settings.json")


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------------------
#  Bild -> Höhenkarte
# ---------------------------------------------------------------------------

SVG_PIXELS = 3000        # längste Seite beim Umrechnen von SVG in ein Rasterbild


def open_picture(path):
    """Öffnet ein Rasterbild mit PIL oder eine SVG-Datei (über librsvg/GdkPixbuf,
    mit Transparenz)."""
    if path.lower().endswith((".svg", ".svgz")):
        info = GdkPixbuf.Pixbuf.get_file_info(path)
        if info is None or info[0] is None:
            raise ValueError("SVG-Unterstützung (librsvg) fehlt – bitte Paket librsvg2-common installieren.")
        w0, h0 = max(1, info[1]), max(1, info[2])
        f = SVG_PIXELS / max(w0, h0)
        pb = GdkPixbuf.Pixbuf.new_from_file_at_scale(path, max(1, int(w0 * f)), max(1, int(h0 * f)), True)
        if not pb.get_has_alpha():
            pb = pb.add_alpha(False, 0, 0, 0)
        w, h, rs = pb.get_width(), pb.get_height(), pb.get_rowstride()
        img = Image.frombuffer("RGBA", (w, h), pb.get_pixels(), "raw", "RGBA", rs, 1).copy()
        return img
    img = Image.open(path)
    img.load()
    return img


def load_color(path):
    """Originalbild in Farbe (RGB, uint8) für die Ansicht „Originalbild“;
    transparente Bereiche werden dunkelgrau dargestellt."""
    img = open_picture(path)
    if img.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
        a = np.array(img, dtype=np.float64)
        lo, hi = float(a.min()), float(a.max())
        a = ((a - lo) / (hi - lo) * 255 if hi > lo else a * 0).astype(np.uint8)
        return Image.fromarray(a, "L").convert("RGB")
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, (46, 46, 51, 255))
    return Image.alpha_composite(bg, img).convert("RGB")


def load_image(path):
    """Lädt ein Bild. Liefert (grau, alpha): PIL-Bilder im Modus 'F' mit Werten
    0..1; alpha ist None, wenn das Bild keine Transparenz enthält."""
    img = open_picture(path)
    if img.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
        a = np.array(img, dtype=np.float64)
        lo, hi = float(a.min()), float(a.max())
        a = (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)
        return Image.fromarray(a.astype(np.float32), "F"), None
    alpha = None
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and
                                           "transparency" in img.info):
        img = img.convert("RGBA")
        al = np.asarray(img.getchannel("A"), dtype=np.float32) / 255.0
        if al.min() < 0.99:
            alpha = Image.fromarray(al, "F")
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))   # transparent = tief
        img = Image.alpha_composite(bg, img)
    a = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    return Image.fromarray(a, "F"), alpha


def load_gray(path):
    return load_image(path)[0]


def gaussian_blur(a, sy, sx):
    if sx <= 0 and sy <= 0:
        return a
    if ndi is not None:
        return ndi.gaussian_filter(a, (sy, sx), mode="nearest")
    out = a
    for axis, s in ((0, sy), (1, sx)):
        if s <= 0:
            continue
        r = max(1, int(3 * s))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
        k /= k.sum()
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for idx, w in enumerate(k):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(idx, idx + n)
            acc += w * p[tuple(sl)]
        out = acc
    return out


class Grid:
    """Höhenraster mit Weltkoordinaten (mm)."""

    def __init__(self, z, width, height, depth, origin):
        self.z = z
        self.mask = None          # None = Rechteck, sonst bool-Array (True = Werkstück)
        self.ny, self.nx = z.shape
        self.width = width
        self.height = height
        self.depth = depth
        self.rx = width / (self.nx - 1)
        self.ry = height / (self.ny - 1)
        if origin == "center":
            self.ox, self.oy = width / 2.0, height / 2.0
        else:
            self.ox, self.oy = 0.0, 0.0

    def xw(self, j):
        return np.asarray(j) * self.rx - self.ox

    def yw(self, i):
        return (self.ny - 1 - np.asarray(i)) * self.ry - self.oy

    def to_index(self, x, y):
        j = (x + self.ox) / self.rx
        i = (self.ny - 1) - (y + self.oy) / self.ry
        return i, j


def chamfer_distance(mask, rx, ry):
    """Abstand [mm] jedes Punktes zum nächsten True-Punkt der Maske."""
    if not mask.any():
        return np.full(mask.shape, 1e9)
    return _cone_cut(np.where(mask, 0.0, 1e9), rx, ry, 1.0)


def fill_outside(a, mask):
    """Setzt Werte außerhalb der Maske auf den nächstgelegenen Innenwert,
    damit Filter am Rand nicht den Hintergrund einmischen."""
    if mask.all() or not mask.any():
        return a
    if ndi is not None:
        idx = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        return a[tuple(idx)]
    out = a.copy()
    out[~mask] = a[mask].mean()
    return out


def compute_mask(a, alpha, s, rx, ry):
    """Grundform: None (Rechteck) oder bool-Array, True = gehört zum Werkstück."""
    shape = s["shape"]
    ny, nx = a.shape
    if shape == "rect":
        return None
    if shape in ("ellipse", "circle"):
        yy, xx = np.mgrid[0:ny, 0:nx]
        u = (xx - (nx - 1) / 2) / ((nx - 1) / 2)
        v = (yy - (ny - 1) / 2) / ((ny - 1) / 2)
        m = u * u + v * v <= 1.0 + 1e-9
    elif shape == "alpha":
        if alpha is None:
            return None
        m = alpha >= 0.5
        if ndi is not None:
            # eingeschlossene transparente Flächen: ab Mindestgröße Loch, sonst füllen
            lab, nlab = ndi.label(~m)
            if nlab:
                edge = np.unique(np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1])))
                area = ndi.sum(np.ones_like(lab), lab, np.arange(1, nlab + 1))
                part = float(m.sum()) + float(area[~np.isin(np.arange(1, nlab + 1), edge)].sum())
                keep_hole = np.isin(np.arange(1, nlab + 1), edge)
                if s["bg_holes"]:
                    keep_hole |= area >= part * s["bg_hole_pct"] / 100.0
                fill = np.nonzero(~keep_hole)[0] + 1
                m |= np.isin(lab, fill)
    else:   # "white": heller Hintergrund, der mit dem Bildrand verbunden ist
        white = a >= s["bg_thresh"]
        bg = white
        if ndi is not None:
            lab, nlab = ndi.label(white)
            edge = np.unique(np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1])))
            edge = edge[edge > 0]
            bg = np.isin(lab, edge)
            if s["bg_holes"] and nlab:
                # eingeschlossene weiße Flächen ab Mindestgröße ebenfalls entfernen (Löcher).
                # Mindestgröße als Anteil an der Werkstückfläche -> unabhängig vom Maßstab
                area = ndi.sum(np.ones_like(lab), lab, np.arange(1, nlab + 1))
                part = float((~bg).sum())
                big = np.nonzero(area >= part * s["bg_hole_pct"] / 100.0)[0] + 1
                big = big[~np.isin(big, edge)]
                bg |= np.isin(lab, big)
        m = ~bg
    if shape in ("white", "alpha") and s["shrink"] > 0 and m.any() and not m.all():
        m = m & (chamfer_distance(~m, rx, ry) > s["shrink"] - 1e-9)
    if not m.any():
        return None
    return m


# ---------------------------------------------------------------------------
#  DXF als Grundform (ohne Zusatzbibliothek)
# ---------------------------------------------------------------------------

def _arc_pts(cx, cy, r, a0, a1, seg=0.2):
    """Punkte auf einem Bogen von a0 nach a1 (Bogenmaß, a1 > a0 = gegen Uhrzeiger)."""
    n = max(4, int(math.ceil(abs(a1 - a0) * r / seg)))
    t = np.linspace(a0, a1, n + 1)
    return np.column_stack((cx + r * np.cos(t), cy + r * np.sin(t)))


def _bulge_pts(p, q, b):
    """Polylinien-Segment p->q mit Ausbuchtung b (DXF-Bulge)."""
    if abs(b) < 1e-9:
        return np.array([p, q])
    th = 4 * math.atan(b)
    dx, dy = q[0] - p[0], q[1] - p[1]
    c = math.hypot(dx, dy)
    if c < 1e-12:
        return np.array([p, q])
    r = c / (2 * math.sin(abs(th) / 2))
    mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
    h = math.sqrt(max(r * r - c * c / 4, 0.0))
    sgn = 1 if (b > 0) == (abs(th) < math.pi) else -1
    cx, cy = mx - sgn * h * dy / c, my + sgn * h * dx / c
    a0 = math.atan2(p[1] - cy, p[0] - cx)
    a1 = a0 + th
    pts = _arc_pts(cx, cy, r, a0, a1)
    pts[0], pts[-1] = p, q
    return pts


def _bspline(ctrl, knots, deg, weights=None, n=200):
    ctrl = np.asarray(ctrl, float)
    k = np.asarray(knots, float)
    w = np.ones(len(ctrl)) if weights is None or len(weights) != len(ctrl) else np.asarray(weights, float)
    if len(k) != len(ctrl) + deg + 1:          # fehlende/ungültige Knoten: gleichmäßig, geklemmt
        inner = max(0, len(ctrl) - deg - 1)
        k = np.concatenate((np.zeros(deg + 1), np.arange(1, inner + 1) / (inner + 1), np.ones(deg + 1)))
    t = np.linspace(k[deg], k[len(ctrl)], n)
    out = []
    for tt in t:
        j = np.searchsorted(k, tt, side="right") - 1
        j = min(max(j, deg), len(ctrl) - 1)
        d = [ctrl[i] * w[i] for i in range(j - deg, j + 1)]
        dw = [w[i] for i in range(j - deg, j + 1)]
        for r in range(1, deg + 1):
            for i in range(deg, r - 1, -1):
                ii = i + j - deg
                den = k[ii + deg - r + 1] - k[ii]
                a = 0.0 if den == 0 else (tt - k[ii]) / den
                d[i] = (1 - a) * d[i - 1] + a * d[i]
                dw[i] = (1 - a) * dw[i - 1] + a * dw[i]
        out.append(d[deg] / dw[deg])
    return np.array(out)


def _read_dxf_pairs(path):
    with open(path, "rb") as f:
        raw = f.read()
    if raw.startswith(b"AutoCAD Binary DXF"):
        raise ValueError("Binäre DXF-Dateien werden nicht unterstützt – bitte als ASCII-DXF speichern.")
    lines = raw.decode("utf-8", "replace").splitlines()
    return [(lines[i].strip(), lines[i + 1].strip()) for i in range(0, len(lines) - 1, 2)]


def parse_dxf(path):
    """Liest Konturen aus einer DXF-Datei. Liefert (geschlossene Schleifen als
    (N,2)-Arrays in mm, Anzahl offener Reststücke)."""
    pairs = _read_dxf_pairs(path)
    units = 4
    for i, (c, v) in enumerate(pairs):
        if c == "9" and v == "$INSUNITS" and i + 1 < len(pairs):
            try:
                units = int(pairs[i + 1][1])
            except ValueError:
                pass
            break
    scale = {1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0}.get(units, 1.0)
    # Entitäten aus der ENTITIES-Sektion sammeln
    ents, cur, in_ent = [], None, False
    for i, (c, v) in enumerate(pairs):
        if c == "2" and i > 0 and pairs[i - 1] == ("0", "SECTION"):
            in_ent = v == "ENTITIES"
            continue
        if not in_ent:
            continue
        if c == "0":
            if cur is not None:
                ents.append(cur)
            cur = [v, []]
            if v == "ENDSEC":
                in_ent = False
                cur = None
        elif cur is not None:
            cur[1].append((int(c) if c.lstrip("-").isdigit() else -1, v))
    if cur is not None:
        ents.append(cur)

    closed, pieces = [], []

    def fl(v):
        try:
            return float(v)
        except ValueError:
            return 0.0

    k = 0
    while k < len(ents):
        typ, data = ents[k]
        d = {}
        for c, v in data:
            d.setdefault(c, v)
        if typ == "LINE":
            pieces.append(np.array([[fl(d.get(10, 0)), fl(d.get(20, 0))],
                                    [fl(d.get(11, 0)), fl(d.get(21, 0))]]))
        elif typ == "CIRCLE":
            r = fl(d.get(40, 0))
            if r > 0:
                closed.append(_arc_pts(fl(d.get(10, 0)), fl(d.get(20, 0)), r, 0, 2 * math.pi)[:-1])
        elif typ == "ARC":
            a0, a1 = math.radians(fl(d.get(50, 0))), math.radians(fl(d.get(51, 0)))
            if a1 <= a0:
                a1 += 2 * math.pi
            pieces.append(_arc_pts(fl(d.get(10, 0)), fl(d.get(20, 0)), fl(d.get(40, 0)), a0, a1))
        elif typ == "ELLIPSE":
            cx, cy = fl(d.get(10, 0)), fl(d.get(20, 0))
            mx, my = fl(d.get(11, 1)), fl(d.get(21, 0))
            ratio = fl(d.get(40, 1))
            t0, t1 = fl(d.get(41, 0)), fl(d.get(42, 2 * math.pi))
            if t1 <= t0:
                t1 += 2 * math.pi
            a = math.hypot(mx, my)
            ang = math.atan2(my, mx)
            n = max(16, int(a * (t1 - t0) / 0.2))
            t = np.linspace(t0, t1, n + 1)
            ex, ey = a * np.cos(t), a * ratio * np.sin(t)
            P = np.column_stack((cx + ex * math.cos(ang) - ey * math.sin(ang),
                                 cy + ex * math.sin(ang) + ey * math.cos(ang)))
            if abs((t1 - t0) - 2 * math.pi) < 1e-6:
                closed.append(P[:-1])
            else:
                pieces.append(P)
        elif typ in ("LWPOLYLINE", "POLYLINE"):
            flag = int(fl(d.get(70, 0)))
            verts = []                                  # [x, y, bulge]
            if typ == "LWPOLYLINE":
                for c, v in data:
                    if c == 10:
                        verts.append([fl(v), 0.0, 0.0])
                    elif c == 20 and verts:
                        verts[-1][1] = fl(v)
                    elif c == 42 and verts:
                        verts[-1][2] = fl(v)
            else:
                k += 1
                while k < len(ents) and ents[k][0] == "VERTEX":
                    vd = {}
                    for c, v in ents[k][1]:
                        vd.setdefault(c, v)
                    verts.append([fl(vd.get(10, 0)), fl(vd.get(20, 0)), fl(vd.get(42, 0))])
                    k += 1
            if len(verts) >= 2:
                is_closed = bool(flag & 1)
                segs = []
                m = len(verts) if is_closed else len(verts) - 1
                for i in range(m):
                    p, q = verts[i], verts[(i + 1) % len(verts)]
                    seg = _bulge_pts((p[0], p[1]), (q[0], q[1]), p[2])
                    segs.append(seg if not segs else seg[1:])
                P = np.vstack(segs)
                if is_closed:
                    closed.append(P[:-1])
                else:
                    pieces.append(P)
            if typ == "POLYLINE":
                continue
        elif typ == "SPLINE":
            deg = int(fl(d.get(71, 3)))
            flag = int(fl(d.get(70, 0)))
            ctrl, fit, knots, wts = [], [], [], []
            for c, v in data:
                if c == 10:
                    ctrl.append([fl(v), 0.0])
                elif c == 20 and ctrl:
                    ctrl[-1][1] = fl(v)
                elif c == 11:
                    fit.append([fl(v), 0.0])
                elif c == 21 and fit:
                    fit[-1][1] = fl(v)
                elif c == 40:
                    knots.append(fl(v))
                elif c == 41:
                    wts.append(fl(v))
            if len(ctrl) > deg:
                P = _bspline(ctrl, knots, deg, wts, n=max(50, 20 * len(ctrl)))
            elif len(fit) >= 2:
                P = np.array(fit)
            else:
                P = None
            if P is not None:
                if flag & 1 or np.hypot(*(P[0] - P[-1])) < 1e-6:
                    closed.append(P[:-1] if np.hypot(*(P[0] - P[-1])) < 1e-6 else P)
                else:
                    pieces.append(P)
        k += 1

    # offene Stücke zu geschlossenen Schleifen verketten
    allp = np.vstack(closed + pieces) if (closed or pieces) else np.zeros((0, 2))
    if len(allp) == 0:
        raise ValueError("Die DXF-Datei enthält keine unterstützten Konturen "
                         "(LINE, ARC, CIRCLE, LWPOLYLINE, POLYLINE, ELLIPSE, SPLINE).")
    tol = max(1e-3, 1e-4 * float(np.ptp(allp, axis=0).max()))
    open_left = 0
    pieces = [p for p in pieces if len(p) >= 2]
    while pieces:
        chain = pieces.pop(0)
        changed = True
        while changed:
            changed = False
            if np.hypot(*(chain[0] - chain[-1])) <= tol and len(chain) > 2:
                break
            for i, p in enumerate(pieces):
                if np.hypot(*(p[0] - chain[-1])) <= tol:
                    chain = np.vstack((chain, p[1:]))
                elif np.hypot(*(p[-1] - chain[-1])) <= tol:
                    chain = np.vstack((chain, p[::-1][1:]))
                elif np.hypot(*(p[-1] - chain[0])) <= tol:
                    chain = np.vstack((p, chain[1:]))
                elif np.hypot(*(p[0] - chain[0])) <= tol:
                    chain = np.vstack((p[::-1], chain[1:]))
                else:
                    continue
                pieces.pop(i)
                changed = True
                break
        if np.hypot(*(chain[0] - chain[-1])) <= tol and len(chain) > 3:
            closed.append(chain[:-1])
        else:
            open_left += 1
    loops = [L * scale for L in closed if len(L) >= 3]
    if not loops:
        raise ValueError("Keine geschlossene Kontur in der DXF-Datei gefunden.")
    return loops, open_left


_DXF_CACHE = {}


def load_dxf(path):
    key = (path, os.path.getmtime(path))
    if key not in _DXF_CACHE:
        _DXF_CACHE.clear()
        _DXF_CACHE[key] = parse_dxf(path)
    return _DXF_CACHE[key]


def rasterize_loops(loops, xmin, ymax, r, nx, ny):
    """Exakte Punkt-in-Polygon-Prüfung für alle Rasterpunkte, Gerade-Ungerade-Regel
    (Innenkonturen = Löcher). Rasterpunkt (i, j) liegt bei x = xmin + j*r, y = ymax - i*r."""
    cnt = np.zeros((ny, nx + 1), np.int32)
    for L in loops:
        P = np.vstack((L, L[:1]))
        x1, y1, x2, y2 = P[:-1, 0], P[:-1, 1], P[1:, 0], P[1:, 1]
        # Kanten, die eine Rasterzeile (y = ymax - i*r) kreuzen (halboffene Regel)
        fi1 = (ymax - y1) / r
        fi2 = (ymax - y2) / r
        lo = np.ceil(np.minimum(fi1, fi2)).astype(np.int64)
        hi = np.ceil(np.maximum(fi1, fi2)).astype(np.int64) - 1
        for e in np.nonzero(hi >= lo)[0]:
            rows = np.arange(max(lo[e], 0), min(hi[e], ny - 1) + 1)
            if len(rows) == 0:
                continue
            yr = ymax - rows * r
            t = (yr - y1[e]) / (y2[e] - y1[e])
            xc = x1[e] + t * (x2[e] - x1[e])
            jc = np.clip(np.floor((xc - xmin) / r).astype(np.int64) + 1, 0, nx)
            np.add.at(cnt, (rows, jc), 1)
    # Punkte rechts eines Schnittpunkts werden umgeschaltet
    return (np.cumsum(cnt, axis=1)[:, :nx] % 2).astype(bool)


def grid_sd(grid):
    """Geglätteter vorzeichenbehafteter Abstand zum Umriss [mm] (außen positiv),
    zwischengespeichert. Grundlage für glatte Kanten in STL und Vorschau."""
    if grid.mask is None:
        return None
    if getattr(grid, "_sd", None) is None:
        p = 3
        m = np.pad(grid.mask, p, constant_values=False)
        grid._sd = signed_distance(m, grid.rx, grid.ry)[p:-p, p:-p]
    return grid._sd


def build_heightmap(gray, s, alpha=None, color=None):
    W, H, res = s["width"], s["height"], s["res"]
    dxf_mask = None
    outline = None            # exakte Umrisslinien (lokal, mm ab unterer linker Ecke)
    nx = max(2, int(round(W / res)) + 1)
    ny = max(2, int(round(H / res)) + 1)
    g = gray
    if s["mirror"]:
        g = g.transpose(Image.FLIP_LEFT_RIGHT)
        if alpha is not None:
            alpha = alpha.transpose(Image.FLIP_LEFT_RIGHT)
        if color is not None:
            color = color.transpose(Image.FLIP_LEFT_RIGHT)
    rgb = None
    if s["shape"] == "dxf" and not s["dxf_file"]:
        raise ValueError("Für die Grundform „Aus DXF-Datei“ bitte eine DXF-Datei wählen.")
    if s["shape"] in ("circle", "dxf"):
        # Kreis bzw. DXF-Form: Bild mittig (verschiebbar) auf der Fläche der Form;
        # außerhalb des Bildes wird mit der Randfarbe des Bildes aufgefüllt.
        if s["shape"] == "dxf":
            loops, _ = load_dxf(s["dxf_file"])
            f = s["dxf_scale"] / 100.0
            loops = [L * f for L in loops]
            allp = np.vstack(loops)
            # Rand von 1,5 Rasterweiten: gerade DXF-Kanten liegen dann zwischen den
            # Rasterpunkten statt genau darauf (sonst fehlt einseitig eine Zeile)
            xmin, ymin = allp.min(axis=0) - 1.5 * res
            xmax, ymax = allp.max(axis=0) + 1.5 * res
            DW, DH = max(xmax - xmin, 1e-3), max(ymax - ymin, 1e-3)
        else:
            DW = DH = s["circle_d"] if s["circle_d"] > 0 else math.hypot(W, H)
        nxc = max(3, int(round(DW / res)) + 1)
        r = DW / (nxc - 1)
        nyc = max(3, int(round(DH / r)) + 1)
        DH = r * (nyc - 1)
        n = (nyc, nxc)
        nxi = max(2, int(round(W / r)) + 1)
        nyi = max(2, int(round(H / r)) + 1)
        ai = np.asarray(g.resize((nxi, nyi), Image.BICUBIC), dtype=np.float64).clip(0.0, 1.0)
        border = np.concatenate((ai[0], ai[-1], ai[:, 0], ai[:, -1]))
        a = np.full(n, float(np.median(border)))
        j0 = int(round((nxc - nxi) / 2 + s["img_dx"] / r))
        i0 = int(round((nyc - nyi) / 2 - s["img_dy"] / r))

        def place(dst, src):
            di0, dj0 = max(0, i0), max(0, j0)
            di1, dj1 = min(nyc, i0 + nyi), min(nxc, j0 + nxi)
            if di1 > di0 and dj1 > dj0:
                dst[di0:di1, dj0:dj1] = src[di0 - i0:di1 - i0, dj0 - j0:dj1 - j0]

        place(a, ai)
        if color is not None:
            ci = np.asarray(color.resize((nxi, nyi), Image.BICUBIC), dtype=np.uint8)
            cb = np.concatenate((ci[0], ci[-1], ci[:, 0], ci[:, -1]))
            rgb = np.empty(n + (3,), np.uint8)
            rgb[:] = np.median(cb, axis=0).astype(np.uint8)
            place(rgb, ci)
        if alpha is not None:
            al = np.zeros(n)
            place(al, np.asarray(alpha.resize((nxi, nyi), Image.BILINEAR), dtype=np.float64))
            alpha = al
        if s["shape"] == "dxf":
            dxf_mask = rasterize_loops(loops, xmin, ymin + DH, r, nxc, nyc)
            outline = [L - np.array([xmin, ymin]) for L in loops]
        else:
            t = np.linspace(0, 2 * math.pi, 1441)[:-1]
            outline = [np.column_stack((DW / 2 + DW / 2 * np.cos(t), DH / 2 + DW / 2 * np.sin(t)))]
        W, H = DW, DH
        nx, ny = nxc, nyc
    else:
        g = g.resize((nx, ny), Image.BICUBIC)
        a = np.asarray(g, dtype=np.float64).clip(0.0, 1.0)
        if color is not None:
            rgb = np.asarray(color.resize((nx, ny), Image.BICUBIC), dtype=np.uint8)
        if alpha is not None:
            alpha = np.asarray(alpha.resize((nx, ny), Image.BILINEAR), dtype=np.float64)
    src = a.copy()
    rmin = min(W / (nx - 1), H / (ny - 1))
    mask = compute_mask(a, alpha, s, W / (nx - 1), H / (ny - 1)) if dxf_mask is None \
        else (dxf_mask if dxf_mask.any() else None)
    if mask is not None and s["shape"] in ("white", "alpha"):
        # Raster auf das Werkstück zuschneiden (1 Punkt Rand): Nullpunkt und Maße
        # beziehen sich dann auf das Werkstück statt auf das ganze Bild
        rx0, ry0 = W / (nx - 1), H / (ny - 1)
        rows = np.nonzero(mask.any(axis=1))[0]
        cols = np.nonzero(mask.any(axis=0))[0]
        i0, i1 = max(0, rows[0] - 1), min(ny - 1, rows[-1] + 1)
        j0, j1 = max(0, cols[0] - 1), min(nx - 1, cols[-1] + 1)
        sl = (slice(i0, i1 + 1), slice(j0, j1 + 1))
        a, src, mask = a[sl], src[sl], mask[sl]
        if rgb is not None:
            rgb = rgb[sl]
        ny, nx = a.shape
        W, H = (nx - 1) * rx0, (ny - 1) * ry0
    if mask is not None:
        a = fill_outside(a, mask)
    if s["median"] > 0:                       # Entrauschen: entfernt Einzelspitzen
        k = max(3, int(round(s["median"] / rmin)) | 1)
        if ndi is not None:
            a = ndi.median_filter(a, size=k, mode="nearest")
        else:
            from PIL import ImageFilter
            a = np.asarray(Image.fromarray(a.astype(np.float32), "F")
                           .filter(ImageFilter.MedianFilter(min(k, 25))), dtype=np.float64)
    if s["blur"] > 0:
        a = gaussian_blur(a, s["blur"] / (H / (ny - 1)), s["blur"] / (W / (nx - 1)))
    if s["normalize"]:
        ins = a[mask] if mask is not None else a
        lo, hi = ins.min(), ins.max()
        if hi - lo > 1e-9:
            a = (a - lo) / (hi - lo)
    if s["invert"]:
        a = 1.0 - a
    if abs(s["gamma"] - 1.0) > 1e-6:
        a = np.power(a, s["gamma"])
    z = (a - 1.0) * s["depth"]               # weiß = 0, schwarz = -Tiefe
    if 0 < s["slope"] < 90:
        z = limit_slope(z, W / (nx - 1), H / (ny - 1), s["slope"], s["slope_mode"])
    z = np.clip(z, -s["depth"], 0.0)
    if mask is not None:
        z[~mask] = -s["depth"]
    grid = Grid(z, W, H, s["depth"], s["origin"])
    grid.mask = mask
    grid.src = src            # Bild in Rasterauflösung (für die Ansicht „Originalbild“)
    grid.src_rgb = rgb        # dasselbe in Originalfarben (oder None)
    if s["shape"] == "ellipse":
        t = np.linspace(0, 2 * math.pi, 1441)[:-1]
        outline = [np.column_stack((W / 2 + W / 2 * np.cos(t), H / 2 + H / 2 * np.sin(t)))]
    grid.outline = outline if mask is not None else None
    return grid


def _cone_cut(z, rx, ry, k):
    """Senkt z so weit ab, dass |dz| <= k * Abstand zu allen 8 Nachbarn gilt
    (Chamfer-Verfahren: je ein Durchlauf von oben nach unten und zurück)."""
    z = z.copy()
    ny, nx = z.shape
    kx, ky, kd = k * rx, k * ry, k * math.hypot(rx, ry)
    ramp = kx * np.arange(nx)

    def horiz(row):
        row = np.minimum(row, ramp + np.minimum.accumulate(row - ramp))
        r = row[::-1]
        r = np.minimum(r, ramp + np.minimum.accumulate(r - ramp))
        return r[::-1]

    for order in (range(ny), range(ny - 1, -1, -1)):
        prev = None
        for i in order:
            row = z[i]
            if prev is not None:
                row = np.minimum(row, prev + ky)
                row[1:] = np.minimum(row[1:], prev[:-1] + kd)
                row[:-1] = np.minimum(row[:-1], prev[1:] + kd)
            row = horiz(row)
            z[i] = row
            prev = row
    return z


def _cone_pass(z, rx, ry, k, sign):
    return _cone_cut(z, rx, ry, k) if sign > 0 else -_cone_cut(-z, rx, ry, k)


def limit_slope(z, rx, ry, angle, mode="mid"):
    """Begrenzt den Flankenwinkel (verhindert Nadeln/Spitzen).
    mode: 'cut' = Spitzen abtragen, 'add' = Material ergänzen, 'mid' = Mittelwert
    (Konturen bleiben an ihrem Ort)."""
    k = math.tan(math.radians(angle))
    if mode == "cut":
        r = _cone_pass(z, rx, ry, k, +1)
    elif mode == "add":
        r = _cone_pass(z, rx, ry, k, -1)
    else:
        r = 0.5 * (_cone_pass(z, rx, ry, k, +1) + _cone_pass(z, rx, ry, k, -1))
    return np.clip(r, z.min(), z.max())


# ---------------------------------------------------------------------------
#  3D-Vorschau (Software-Renderer, nur numpy – keine OpenGL-Abhängigkeit)
# ---------------------------------------------------------------------------

def _bilinear(img, fi, fj, outside):
    ny, nx = img.shape
    ok = (fi >= 0) & (fi <= ny - 1) & (fj >= 0) & (fj <= nx - 1)
    fi = np.clip(fi, 0, ny - 1.000001)
    fj = np.clip(fj, 0, nx - 1.000001)
    i0 = fi.astype(np.int32)
    j0 = fj.astype(np.int32)
    ti, tj = fi - i0, fj - j0
    v = (img[i0, j0] * (1 - ti) * (1 - tj) + img[i0, j0 + 1] * (1 - ti) * tj
         + img[i0 + 1, j0] * ti * (1 - tj) + img[i0 + 1, j0 + 1] * ti * tj)
    return np.where(ok, v, outside), ok


def project3d(grid, base, W, H, az, el, zoom=1.0, pan=(0.0, 0.0), zscale=1.0):
    """Liefert eine Funktion (x, y, z) -> (sx, sy), die Weltkoordinaten
    (wie im G-Code, Z = 0 an der Oberfläche) genau wie render3d abbildet."""
    Wd, Hd = grid.width, grid.height
    zb = -grid.depth - base
    a, e = math.radians(az), math.radians(max(5.0, min(90.0, el)))
    Rv = (math.cos(a), -math.sin(a))
    Dv = (math.sin(a), math.cos(a))
    se, ce = math.sin(e), math.cos(e)
    cx, cy, cz = Wd / 2, Hd / 2, zb * zscale / 2
    corners = np.array([[x, y, z] for x in (0, Wd) for y in (0, Hd) for z in (0, zb * zscale)])
    u = (corners[:, 0] - cx) * Rv[0] + (corners[:, 1] - cy) * Rv[1]
    v = (corners[:, 0] - cx) * Dv[0] + (corners[:, 1] - cy) * Dv[1]
    yu = v * se + (corners[:, 2] - cz) * ce
    s = 0.9 * min(W / max(np.ptp(u), 1e-6), H / max(np.ptp(yu), 1e-6)) * zoom

    def proj(x, y, z):
        xl, yl = np.asarray(x) + grid.ox - cx, np.asarray(y) + grid.oy - cy
        uu = xl * Rv[0] + yl * Rv[1]
        vv = xl * Dv[0] + yl * Dv[1]
        return (W / 2 + pan[0] + uu * s,
                H / 2 + pan[1] - s * (vv * se + (np.asarray(z) * zscale - cz) * ce))
    return proj


def render3d(grid, base, W, H, az, el, zoom=1.0, pan=(0.0, 0.0), zscale=1.0, grads=None):
    """Orthografische 3D-Ansicht des Reliefs inkl. Sockel. Liefert RGB (H,W,3) uint8."""
    W, H = max(8, int(W)), max(8, int(H))
    Wd, Hd = grid.width, grid.height
    zb = -grid.depth - base
    a, e = math.radians(az), math.radians(max(5.0, min(90.0, el)))
    Rv = np.array([math.cos(a), -math.sin(a)])        # Bildschirm rechts (in XY)
    Dv = np.array([math.sin(a), math.cos(a)])         # Blickrichtung (in XY)
    se, ce = math.sin(e), math.cos(e)
    cx, cy, cz = Wd / 2, Hd / 2, zb * zscale / 2
    corners = np.array([[x, y, z] for x in (0, Wd) for y in (0, Hd) for z in (0, zb * zscale)])
    u = (corners[:, 0] - cx) * Rv[0] + (corners[:, 1] - cy) * Rv[1]
    v = (corners[:, 0] - cx) * Dv[0] + (corners[:, 1] - cy) * Dv[1]
    yu = v * se + (corners[:, 2] - cz) * ce
    s = 0.9 * min(W / max(np.ptp(u), 1e-6), H / max(np.ptp(yu), 1e-6)) * zoom
    vmin, vmax = v.min(), v.max()
    dv = 0.9 / (s * max(se, 0.12))
    R = int(min(4000, math.ceil((vmax - vmin) / dv) + 1)) + 2
    dv = (vmax - vmin) / (R - 3)
    vs = (vmin + (np.arange(R) - 2) * dv)[:, None]     # vorn -> hinten (2 Bodenzeilen davor)
    us = ((np.arange(W) - W / 2 - pan[0]) / s)[None, :]
    X = cx + us * Rv[0] + vs * Dv[0]
    Y = cy + us * Rv[1] + vs * Dv[1]
    fj = X / grid.rx
    fi = (grid.ny - 1) - Y / grid.ry
    zsrc = grid.z
    if grid.mask is not None:
        # außerhalb mit dem nächsten Randwert auffüllen, damit die Kante beim
        # Interpolieren nicht absackt (nur für die Anzeige)
        if getattr(grid, "_zfill", None) is None:
            grid._zfill = fill_outside(grid.z, grid.mask)
        zsrc = grid._zfill
    Z, inside = _bilinear(zsrc, fi, fj, zb)
    if grid.mask is not None:
        sdv, _ = _bilinear(grid_sd(grid), fi, fj, 1e9)
        inside &= sdv < 0
        Z = np.where(inside, Z, zb)
    Z = Z * zscale
    ytop = H / 2 + pan[1] - s * (vs * se + (Z - cz) * ce)
    # Sichtbarkeit: Zeilen von vorn nach hinten, laufendes Minimum der Bildschirmhöhe
    M = np.minimum.accumulate(ytop, axis=0)
    p = np.ceil(M).astype(np.int64)
    prev = np.vstack((np.full((1, W), H, np.int64), p[:-1]))
    valid = (p < prev) & (p < H)
    p = np.clip(p, 0, H - 1)
    rows = np.broadcast_to(np.arange(R)[:, None], (R, W))
    cols = np.broadcast_to(np.arange(W)[None, :], (R, W))
    marker = np.full((H, W), -1, np.int64)
    # bei gleicher Pixelzeile gewinnt die vorderste Zeile -> von hinten nach vorn schreiben
    vr, vc, vp = rows[valid][::-1], cols[valid][::-1], p[valid][::-1]
    marker[vp, vc] = vr
    pos = np.where(marker >= 0, np.arange(H)[:, None], -1)
    last = np.maximum.accumulate(pos, axis=0)
    has = last >= 0
    rv = marker[np.where(has, last, 0), np.arange(W)[None, :]]
    rv = np.where(has, rv, 0)
    # Schattierung
    if grads is None:
        gy, gx = np.gradient(grid.z, grid.ry, grid.rx)
        grads = (gx, -gy)
    gxs, _ = _bilinear(grads[0], fi, fj, 0.0)
    gys, _ = _bilinear(grads[1], fi, fj, 0.0)
    gxs *= zscale
    gys *= zscale
    L = np.array([-0.45 * Rv[0] - 0.55 * Dv[0], -0.45 * Rv[1] - 0.55 * Dv[1], 0.75])
    L /= np.linalg.norm(L)
    nrm = np.sqrt(gxs ** 2 + gys ** 2 + 1)
    lam = np.clip((-gxs * L[0] - gys * L[1] + L[2]) / nrm, 0, 1)
    shade = 0.22 + 0.78 * lam
    wall = 0.22 + 0.78 * max(0.0, -(L[0] * Dv[0] + L[1] * Dv[1])) * 0.8
    cidx = np.arange(W)[None, :]
    sh = shade[rv, cidx]
    ins = inside[rv, cidx] & has
    yy = np.arange(H)[:, None]
    front_out = ~inside[np.maximum(rv - 1, 0), cidx] | (rv == 0)
    is_wall = ins & front_out & (yy > ytop[rv, cidx] + 1.0)
    sh = np.where(is_wall, wall, sh)
    col = np.array([0.80, 0.82, 0.86])
    img = sh[..., None] * col
    bg = np.array([0.18, 0.18, 0.20])
    img = np.where(ins[..., None], img, bg)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def hillshade(grid):
    gy, gx = np.gradient(grid.z, grid.ry, grid.rx)
    dzdx, dzdy = gx, -gy                       # Zeilenindex wächst nach unten
    az, alt = math.radians(315.0), math.radians(45.0)
    lx, ly, lz = math.cos(alt) * math.cos(az), -math.cos(alt) * math.sin(az), math.sin(alt)
    lx, ly = -abs(lx), abs(ly)                 # Licht von oben links
    norm = np.sqrt(dzdx ** 2 + dzdy ** 2 + 1.0)
    shade = (-dzdx * lx - dzdy * ly + lz) / norm
    return np.clip(shade, 0.0, 1.0)


# ---------------------------------------------------------------------------
#  Werkzeugkorrektur (Drop-Cutter auf dem Raster)
# ---------------------------------------------------------------------------

def tool_kernel(tool, rx, ry, extra=0.0):
    R = tool["dia"] / 2.0 + extra
    kx, ky = int(R / rx), int(R / ry)
    jj, ii = np.meshgrid(np.arange(-kx, kx + 1), np.arange(-ky, ky + 1))
    d = np.hypot(jj * rx, ii * ry)
    fp = d <= R + 1e-9
    if tool["type"] == "ball":
        drop = R - np.sqrt(np.clip(R * R - d * d, 0.0, None))
    elif tool["type"] == "vbit":
        half = math.radians(max(1.0, min(179.0, tool.get("angle", 60.0))) / 2.0)
        drop = d / math.tan(half)
    else:
        drop = np.zeros_like(d)
    return fp, np.where(fp, drop, 0.0)


def compensate(grid, tool, extra=0.0, progress=None):
    """Höhe der Werkzeugspitze, bei der das Werkzeug das Relief gerade
    berührt (für jeden Rasterpunkt). extra = Aufmaß."""
    z = grid.z
    fp, drop = tool_kernel(tool, grid.rx, grid.ry, extra)
    if ndi is not None:
        out = ndi.grey_dilation(z, footprint=fp, structure=-drop,
                                mode="constant", cval=-1e9)
    else:
        ky, kx = fp.shape[0] // 2, fp.shape[1] // 2
        ny, nx = z.shape
        zp = np.full((ny + 2 * ky, nx + 2 * kx), -1e9)
        zp[ky:ky + ny, kx:kx + nx] = z
        out = np.full_like(z, -1e9)
        offs = np.argwhere(fp)
        for n, (a, b) in enumerate(offs):
            np.maximum(out, zp[a:a + ny, b:b + nx] - drop[a, b], out=out)
            if progress and n % 50 == 0:
                progress(n / len(offs), "Werkzeugkorrektur …")
    return out + extra


# ---------------------------------------------------------------------------
#  Bahnen
# ---------------------------------------------------------------------------

class Poly:
    """Zusammenhängender Vorschubzug (G1). pts: (N,3) Weltkoordinaten."""
    __slots__ = ("pts", "start", "end", "floor", "approach")

    def __init__(self, pts, start, end, floor, approach):
        self.pts, self.start, self.end = pts, start, end
        self.floor, self.approach = floor, approach


def simplify(pts, tol):
    """Punktreduktion (Douglas-Peucker, Z-Abweichung entlang der Bahn)."""
    n = len(pts)
    if n < 3:
        return pts
    d1 = pts[1:] - pts[:-1]
    cr = np.cross(d1[:-1], d1[1:])
    dot = np.einsum("ij,ij->i", d1[:-1], d1[1:])
    bend = (np.linalg.norm(cr, axis=1) > 1e-12) | (dot <= 0)
    p = pts[np.concatenate(([0], np.nonzero(bend)[0] + 1, [n - 1]))]
    m = len(p)
    if m < 3:
        return p
    # Bahnparameter = Weglänge in XY; Fehler wird senkrecht (in Z) gemessen,
    # damit auch an steilen Flanken max. 'tol' Abweichung entsteht.
    t = np.concatenate(([0.0], np.cumsum(np.hypot(*(p[1:, :2] - p[:-1, :2]).T))))
    z = p[:, 2]
    keep = np.zeros(m, bool)
    keep[0] = keep[-1] = True
    stack = [(0, m - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        dt = t[b] - t[a]
        tt = t[a + 1:b]
        if dt < 1e-12:
            dist = np.abs(z[a + 1:b] - z[a]) + 1.0     # Punkte nie verwerfen
        else:
            dist = np.abs(z[a + 1:b] - (z[a] + (z[b] - z[a]) * (tt - t[a]) / dt))
        k = int(np.argmax(dist))
        if dist[k] > tol:
            mid = a + 1 + k
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    return p[keep]


def simplify3d(pts, tol):
    """Punktreduktion für in XY gekrümmte Bahnen: ein Punkt darf entfallen, wenn er
    sowohl in XY (senkrecht zur Sehne) als auch in Z höchstens 'tol' abweicht."""
    m = len(pts)
    if m < 3:
        return pts
    keep = np.zeros(m, bool)
    keep[0] = keep[-1] = True
    stack = [(0, m - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = pts[b] - pts[a]
        L2 = float(seg[0] ** 2 + seg[1] ** 2)
        v = pts[a + 1:b] - pts[a]
        if L2 < 1e-18:
            dist = np.linalg.norm(v, axis=1) + 1.0
        else:
            t = np.clip((v[:, 0] * seg[0] + v[:, 1] * seg[1]) / L2, 0, 1)
            dxy = np.hypot(v[:, 0] - t * seg[0], v[:, 1] - t * seg[1])
            dz = np.abs(v[:, 2] - t * seg[2])
            dist = np.maximum(dxy, dz)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            mid = a + 1 + k
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    return pts[keep]


def line_indices(grid, direction, stepover):
    """Liefert Liste von (I, J)-Indexarrays je Rasterbahn."""
    lines = []
    if direction == "x":
        step = max(1.0, stepover / grid.ry)
        rows = np.unique(np.append(np.round(np.arange(0, grid.ny - 0.5, step)),
                                   grid.ny - 1)).astype(int)[::-1]   # von unten (Y=0) nach oben
        J = np.arange(grid.nx)
        for i in rows:
            lines.append((np.full(grid.nx, i), J))
    else:
        step = max(1.0, stepover / grid.rx)
        cols = np.unique(np.append(np.round(np.arange(0, grid.nx - 0.5, step)), grid.nx - 1)).astype(int)
        I = np.arange(grid.ny)[::-1]               # von unten nach oben
        for j in cols:
            lines.append((I, np.full(grid.ny, j)))
    return lines


def runs_of(mask, gap, ext):
    m = np.concatenate(([0], mask.astype(np.int8), [0]))
    d = np.diff(m)
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0] - 1
    n = len(mask)
    merged = []
    for s, e in zip(starts, ends):
        s, e = max(0, s - ext), min(n - 1, e + ext)
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def make_poly(grid, I, J, Z, floor, approach, tol):
    pts = np.column_stack((grid.xw(J), grid.yw(I), Z))
    pts = simplify(pts, tol)
    return Poly(pts, (int(I[0]), int(J[0])), (int(I[-1]), int(J[-1])), floor, approach)


def link_polys(polys, grid, comp, max_link):
    """Verbindet benachbarte Züge ohne Rückzug. Die Verbindungshöhe ist das
    Maximum der korrigierten Fläche im überstrichenen Rechteck -> kollisionsfrei."""
    if not polys:
        return []
    out = [polys[0]]
    for p in polys[1:]:
        cur = out[-1]
        (i1, j1), (i2, j2) = cur.end, p.start
        dist = math.hypot((i2 - i1) * grid.ry, (j2 - j1) * grid.rx)
        if max_link > 0 and dist <= max_link:
            # Rechteck aus den echten Endpunkten (auf- bzw. abgerundet), damit auch
            # Zellen zwischen Rasterpunkten vollständig erfasst werden
            ia, ja = grid.to_index(cur.pts[-1, 0], cur.pts[-1, 1])
            ib, jb = grid.to_index(p.pts[0, 0], p.pts[0, 1])
            r0 = max(0, int(math.floor(min(ia, ib, i1, i2))))
            r1 = min(grid.ny - 1, int(math.ceil(max(ia, ib, i1, i2))))
            c0 = max(0, int(math.floor(min(ja, jb, j1, j2))))
            c1 = min(grid.nx - 1, int(math.ceil(max(ja, jb, j1, j2))))
            zl = float(comp[r0:r1 + 1, c0:c1 + 1].max())
            zl = max(zl, p.floor, cur.floor, cur.pts[-1, 2], p.pts[0, 2])
            link = np.array([[cur.pts[-1, 0], cur.pts[-1, 1], zl],
                             [p.pts[0, 0], p.pts[0, 1], zl]])
            cur.pts = np.vstack((cur.pts, link, p.pts))
            cur.end = p.end
            cur.approach = max(cur.approach, p.approach)
        else:
            out.append(p)
    return out


def cam_grid(grid, band, margin=0.0):
    """Für die Bahnberechnung: Außerhalb der Grundform bleibt das Rohteil stehen
    (Z = 0); nur ein Ring der Breite 'band' um die Form wird auf Relieftiefe
    gefräst. Das Raster wird dafür ringsum um band + margin erweitert, damit die
    Ringnut nicht am Bildrand abgeschnitten wird.
    Liefert (Grid, erlaubte Werkzeugmittelpunkte oder None)."""
    if grid.mask is None:
        return grid, None
    g = padded_grid(grid, band + margin)
    dist = chamfer_distance(g.mask, grid.rx, grid.ry)
    g.z[dist > band] = 0.0
    return g, dist <= band


def padded_grid(grid, pad_mm):
    """Kopie des Rasters, ringsum um pad_mm erweitert (außen: Maske False,
    Höhe = Relieftiefe). Weltkoordinaten bleiben unverändert."""
    import copy
    px = int(math.ceil(pad_mm / grid.rx)) + 1
    py = int(math.ceil(pad_mm / grid.ry)) + 1
    m0 = grid.mask if grid.mask is not None else np.ones(grid.z.shape, bool)
    g = copy.copy(grid)
    g.mask = np.pad(m0, ((py, py), (px, px)), constant_values=False)
    g.z = np.pad(grid.z, ((py, py), (px, px)), constant_values=-grid.depth)
    g.ny, g.nx = g.z.shape
    g.width = grid.width + 2 * px * grid.rx
    g.height = grid.height + 2 * py * grid.ry
    g.ox = grid.ox + px * grid.rx
    g.oy = grid.oy + py * grid.ry
    return g


# ---------------------------------------------------------------------------
#  Außenkontur (Ausschneiden)
# ---------------------------------------------------------------------------

def signed_distance(mask, rx, ry):
    """Vorzeichenbehafteter Abstand [mm] zum Umriss: außen positiv, innen negativ,
    leicht geglättet (entfernt die Pixeltreppe)."""
    if ndi is not None:
        sd = (ndi.distance_transform_edt(~mask, sampling=(ry, rx))
              - ndi.distance_transform_edt(mask, sampling=(ry, rx)))
    else:
        sd = chamfer_distance(mask, rx, ry) - chamfer_distance(~mask, rx, ry)
    # Abstände sind bis zur Mitte der Randpunkte gemessen; die eigentliche Kante
    # liegt eine halbe Rasterweite davor -> korrigieren
    h = 0.25 * (rx + ry)
    sd = np.where(sd > 0, sd - h, sd + h)
    return gaussian_blur(sd, 1.0, 1.0)


def marching_loops(f):
    """Geschlossene Konturlinien f = 0 (Marching Squares). Liefert Liste von
    (N,2)-Arrays mit (i, j) in Rasterkoordinaten. Rand von f muss > 0 sein."""
    neg = f < 0
    c = (neg[:-1, :-1].astype(np.int8) + neg[:-1, 1:] * 2 + neg[1:, 1:] * 4 + neg[1:, :-1] * 8)
    cells = np.argwhere((c > 0) & (c < 15))
    adj = {}

    def link(a, b):
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    for i, j in cells:
        top = ("h", i, j) if neg[i, j] != neg[i, j + 1] else None
        right = ("v", i, j + 1) if neg[i, j + 1] != neg[i + 1, j + 1] else None
        bottom = ("h", i + 1, j) if neg[i + 1, j] != neg[i + 1, j + 1] else None
        left = ("v", i, j) if neg[i, j] != neg[i + 1, j] else None
        e = [x for x in (top, right, bottom, left) if x is not None]
        if len(e) == 2:
            link(e[0], e[1])
        elif len(e) == 4:
            center = (f[i, j] + f[i, j + 1] + f[i + 1, j] + f[i + 1, j + 1]) / 4 < 0
            if center == neg[i, j]:
                link(top, right)
                link(bottom, left)
            else:
                link(top, left)
                link(right, bottom)

    def coord(n):
        k, i, j = n
        if k == "h":
            a, b = f[i, j], f[i, j + 1]
            return (i, j + a / (a - b))
        a, b = f[i, j], f[i + 1, j]
        return (i + a / (a - b), j)

    loops, seen = [], set()
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [], None, start
        while True:
            seen.add(cur)
            loop.append(coord(cur))
            nb = adj[cur]
            nxt = nb[0] if nb[0] != prev or len(nb) < 2 else nb[1]
            if len(nb) >= 2 and nb[0] == nb[1]:
                nxt = nb[0]
            prev, cur = cur, nxt
            if cur == start or cur in seen:
                break
        if len(loop) >= 3:
            loops.append(np.array(loop))
    return loops


def contour_warnings(grid, s):
    """Hinweise zur Kontur, z. B. Löcher, in die der Konturfräser nicht passt."""
    if ndi is None:
        return []
    off = s["c_dia"] / 2 + s["c_offset"]
    g = padded_grid(grid, off + 2.0)
    lab, n = ndi.label(~g.mask)
    if n < 2:
        return []
    sd = signed_distance(g.mask, g.rx, g.ry)
    outer = lab[0, 0]
    small = 0
    for l in range(1, n + 1):
        if l != outer and sd[lab == l].max() <= off:
            small += 1
    if small:
        return ["%d Loch/Löcher zu klein für Konturfräser Ø %s mm – werden nicht gefräst"
                % (small, fmt(s["c_dia"]))]
    return []


def contour_paths(grid, s, m, progress):
    """Außenkontur mit Schaftfräser, Werkzeugmittelpunkt um Radius + Aufmaß
    außerhalb des Umrisses, in Zustellungen bis durch das Material, optional
    mit Haltestegen."""
    D = s["c_dia"]
    off = D / 2 + s["c_offset"]
    progress(0.0, "Kontur: Umriss bestimmen …")
    g = padded_grid(grid, off + 2.0 + 3 * max(grid.rx, grid.ry))
    sd = signed_distance(g.mask, g.rx, g.ry)
    progress(0.3, "Kontur: Bahn berechnen …")
    thick = s["depth"] + s["base"]                 # Materialdicke
    zf = -(thick + s["c_through"])                 # Endtiefe
    levels = []
    k = 1
    while True:
        lv = -k * s["c_stepdown"]
        if lv <= zf + 1e-9:
            levels.append(zf)
            break
        levels.append(lv)
        k += 1
    tab_top = -thick + s["c_tab_h"]
    loops = []
    for L in marching_loops(sd - off):
        x = L[:, 1] * g.rx - g.ox
        y = (g.ny - 1 - L[:, 0]) * g.ry - g.oy
        P = np.column_stack((x, y))
        seg = np.diff(np.vstack((P, P[:1])), axis=0)
        per = np.hypot(seg[:, 0], seg[:, 1]).sum()
        if per < 2 * D:
            continue
        # Orientierung: Werkstück rechts der Fahrtrichtung = Gleichlauf (bei M3)
        d = seg[0] / max(np.hypot(*seg[0]), 1e-9)
        tp = P[0] + seg[0] / 2 + 0.5 * min(g.rx, g.ry) * np.array([d[1], -d[0]])
        ti, tj = g.to_index(tp[0], tp[1])
        sv, _ = _bilinear(sd, np.array([ti]), np.array([tj]), 1e9)
        if sv[0] > off:
            P = P[::-1]
        area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
        outer = area < 0                           # im Uhrzeigersinn = Außenkontur
        if s["c_dir"] == "conv":
            P = P[::-1]
        loops.append((abs(area), outer, P))
    loops.sort(key=lambda t: (t[1], t[0]))         # Innenkonturen zuerst
    polys = []
    for _, outer, P in loops:
        Q = np.vstack((P, P[:1]))
        # verdichten (max. 0,5 mm), damit Haltestege sauber sitzen
        segl = np.hypot(*np.diff(Q, axis=0).T)
        dens = [Q[:1]]
        for a, b, l in zip(Q[:-1], Q[1:], segl):
            n = max(1, int(math.ceil(l / 0.5)))
            dens.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
        Q = np.vstack(dens)
        sl = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))))
        total = sl[-1]
        intab = np.zeros(len(Q), bool)
        ntab = s["c_tabs"] if outer and s["c_tab_h"] > 0 else 0
        if ntab > 0:
            half = (s["c_tab_w"] + D) / 2
            for t in range(ntab):
                c = total * (t + 0.5) / ntab
                dd = np.abs(sl - c)
                dd = np.minimum(dd, total - dd)
                intab |= dd <= half
        parts = []
        for lv in levels:
            z = np.full(len(Q), lv)
            if ntab > 0 and lv < tab_top:
                z[intab] = tab_top
            pts = simplify3d(np.column_stack((Q, z)), max(m["tol"], 0.002))
            parts.append(pts)
        pts = np.vstack(parts)
        polys.append(Poly(pts, None, None, -1e9, m["clearance"]))
    progress(1.0, "Kontur fertig")
    return polys


def groove_width(s):
    d = [s["r_dia"]] if s["r_enable"] else []
    d += [s["f_dia"]] if s["f_enable"] else []
    return max(d or [1.0]) + 1.0


def directions(code):
    return {"x": ["x"], "y": ["y"], "xy": ["x", "y"]}[code]


def loop_z(comp, L):
    """Z entlang einer Bahn in Rasterkoordinaten L (N,2): bilinear aus der
    korrigierten Fläche, plus Ausgleich des Durchhangs der Sehnen in den Zellen
    (die gerade Verbindung kann sonst unter der Fläche liegen)."""
    ny, nx = comp.shape
    z, _ = _bilinear(comp, L[:, 0], L[:, 1], -1e9)
    di, dj = np.diff(L[:, 0]), np.diff(L[:, 1])
    ci = np.clip(np.floor((L[:-1, 0] + L[1:, 0]) / 2).astype(int), 0, ny - 2)
    cj = np.clip(np.floor((L[:-1, 1] + L[1:, 1]) / 2).astype(int), 0, nx - 2)
    dd = comp[ci, cj] - comp[ci, cj + 1] - comp[ci + 1, cj] + comp[ci + 1, cj + 1]
    sag = np.maximum(0.0, -dd * di * dj) / 4.0
    lift = np.zeros(len(z))
    lift[:-1] = sag
    lift[1:] = np.maximum(lift[1:], sag)
    return z + lift


def lift_to_surface(pts, g, comp, spacing=0.05):
    """Prüft jedes Bahnstück dicht gegen die korrigierte Fläche und hebt beide
    Endpunkte um die größte gefundene Unterschreitung an (garantiert kollisionsfrei
    auch nach der Punktreduktion)."""
    if len(pts) < 2:
        return pts
    a, b = pts[:-1], pts[1:]
    L = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
    n = np.ceil(L / spacing).astype(np.int64) + 2
    off = np.concatenate(([0], np.cumsum(n)[:-1]))
    idx = np.repeat(np.arange(len(a)), n)
    t = (np.arange(n.sum()) - off[idx]) / (n[idx] - 1)
    q = a[idx] + (b - a)[idx] * t[:, None]
    i, j = g.to_index(q[:, 0], q[:, 1])
    zc, _ = _bilinear(comp, i, j, -1e9)
    viol = np.maximum.reduceat(zc - q[:, 2], off)
    viol = np.maximum(viol, 0.0)
    lift = np.zeros(len(pts))
    lift[:-1] = viol
    lift[1:] = np.maximum(lift[1:], viol)
    out = pts.copy()
    out[:, 2] += lift
    return out


def _order_loops(loops, pos):
    """Schleifen nach kürzestem Anfahrweg sortieren, Startpunkt jeweils auf den
    nächstgelegenen Punkt drehen. Liefert (Liste, letzte Position)."""
    out = []
    loops = list(loops)
    while loops:
        if pos is None:
            k, idx = 0, 0
        else:
            best = None
            for li, L in enumerate(loops):
                d2 = (L[:, 0] - pos[0]) ** 2 + (L[:, 1] - pos[1]) ** 2
                j = int(np.argmin(d2))
                if best is None or d2[j] < best[0]:
                    best = (d2[j], li, j)
            _, k, idx = best
        L = np.roll(loops.pop(k), -idx, axis=0)
        out.append(L)
        pos = (L[0, 0], L[0, 1])
    return out, pos


def _flat_contour_paths(g, comp, flat, step, m, has_mask, top, pos):
    """Flache Bereiche umrissparallel: Ringe parallel zum Umriss, nur dort
    abgefahren, wo die Fläche flach ist."""
    if has_mask:
        sd = signed_distance(g.mask, g.rx, g.ry)
        off = 0
    else:                                          # Rechteck: Umriss = Rasterrand
        pad = 2
        m0 = np.pad(np.ones(comp.shape, bool), pad, constant_values=False)
        sd = signed_distance(m0, g.rx, g.ry)
        off = pad
    levels = []
    lv = top
    while lv > float(sd.min()):
        levels.append(lv)
        lv -= step
    min_pts = max(3, int(1.0 / min(g.rx, g.ry)))
    out = []
    for lv in levels:
        segs = []
        for L in marching_loops(sd - lv):
            L = L - off
            L[:, 0] = np.clip(L[:, 0], 0, g.ny - 1)
            L[:, 1] = np.clip(L[:, 1], 0, g.nx - 1)
            fl = flat[np.round(L[:, 0]).astype(int), np.round(L[:, 1]).astype(int)]
            if fl.all():
                segs.append(np.vstack((L, L[:1])))
                continue
            if not fl.any():
                continue
            k0 = int(np.argmin(fl))                # an einer nicht flachen Stelle beginnen
            L, fl = np.roll(L, -k0, axis=0), np.roll(fl, -k0)
            for a, b in runs_of(fl, 2, 0):
                if b - a + 1 >= min_pts:
                    segs.append(L[a:b + 1])
        # Reihenfolge: jeweils das nächstgelegene Stück, ggf. umgedreht
        while segs:
            if pos is None:
                k, rev = 0, False
            else:
                best = None
                for si, S in enumerate(segs):
                    for rv, P in ((False, S[0]), (True, S[-1])):
                        d2 = (P[0] - pos[0]) ** 2 + (P[1] - pos[1]) ** 2
                        if best is None or d2 < best[0]:
                            best = (d2, si, rv)
                _, k, rev = best
            S = segs.pop(k)
            if rev:
                S = S[::-1]
            x = S[:, 1] * g.rx - g.ox
            y = (g.ny - 1 - S[:, 0]) * g.ry - g.oy
            z = loop_z(comp, S)
            pts = simplify3d(np.column_stack((x, y, z)), max(0.5 * m["tol"], 0.002))
            pts = lift_to_surface(pts, g, comp)
            out.append(Poly(pts, (int(round(S[0, 0])), int(round(S[0, 1]))),
                            (int(round(S[-1, 0])), int(round(S[-1, 1]))), -1e9,
                            float(z[0]) + m["clearance"]))
            pos = (S[-1, 0], S[-1, 1])
    return out


def finishing_waterline(grid0, s, m, progress, tool):
    """Höhenlinien (Wasserlinien): in dünnen Z-Stufen werden die Linien gleicher
    Höhe der werkzeugkorrigierten Fläche abgefahren – die Bahnen folgen damit
    allen Kanten und Formen im Relief. Flache Bereiche (wo die Höhenlinien weiter
    als der Bahnabstand auseinanderliegen) werden optional zusätzlich gerastert."""
    if grid0.mask is None:
        g, allowed = grid0, None
    else:
        band = groove_width(s)
        g, allowed = cam_grid(grid0, band, band / 2)
    comp = compensate(g, tool, 0.0, lambda f, t: progress(0.25 * f, t))
    # Höhenlinien nur am Werkstück, nicht an der Außenwand der Ringnut (Rohteil)
    near = None
    if allowed is not None:
        near = chamfer_distance(g.mask, g.rx, g.ry) <= max(0.0, band - s["f_dia"] / 2 - 0.5)
    dz = max(0.005, s["f_zstep"])
    step = s["f_stepover"]
    zmin = float(comp[allowed].min()) if allowed is not None else float(comp.min())
    zmax = float(comp[allowed].max()) if allowed is not None else float(comp.max())
    levels = []
    lv = zmax - dz
    while lv > zmin + 1e-6:
        levels.append(lv)
        lv -= dz
    polys = []
    pos = None
    min_len = max(0.5, 2 * min(g.rx, g.ry))
    for n, lv in enumerate(levels):
        f = np.pad(comp - lv, 1, constant_values=1.0)      # Rand außen = „oberhalb“
        loops = [L - 1.0 for L in marching_loops(f)]
        keep = []
        for L in loops:
            L[:, 0] = np.clip(L[:, 0], 0, g.ny - 1)
            L[:, 1] = np.clip(L[:, 1], 0, g.nx - 1)
            if allowed is not None:
                ii = np.round(L[:, 0]).astype(int)
                jj = np.round(L[:, 1]).astype(int)
                if near[ii, jj].mean() < 0.5:              # Wand des Rohteils: weglassen
                    continue
            seg = np.hypot(np.diff(L[:, 0]) * g.ry, np.diff(L[:, 1]) * g.rx).sum()
            if seg < min_len:
                continue
            keep.append(L)
        ordered, pos = _order_loops(keep, pos)
        for L in ordered:
            L = np.vstack((L, L[:1]))
            x = L[:, 1] * g.rx - g.ox
            y = (g.ny - 1 - L[:, 0]) * g.ry - g.oy
            z = np.maximum(loop_z(comp, L), lv)
            pts = simplify3d(np.column_stack((x, y, z)), max(0.5 * m["tol"], 0.002))
            pts = lift_to_surface(pts, g, comp)
            ij = (int(round(L[0, 0])), int(round(L[0, 1])))
            polys.append(Poly(pts, ij, ij, -1e9, float(z[0]) + m["clearance"]))
        if n % 3 == 0:
            progress(0.25 + 0.6 * n / max(1, len(levels)), "Schlichten: Höhenlinien …")
    flat = None
    if s["f_flat"] != "none":
        # flache Bereiche: Steigung so gering, dass Höhenlinien > Bahnabstand auseinander
        gy, gx = np.gradient(comp, g.ry, g.rx)
        flat = np.hypot(gx, gy) < dz / step
        if allowed is not None:
            flat &= allowed
    if s["f_flat"] == "contour":
        polys.extend(_flat_contour_paths(g, comp, flat, step, m, allowed is not None,
                                         groove_width(s) if allowed is not None else 0.0, pos))
        progress(0.95, "Schlichten: flache Bereiche …")
    elif s["f_flat"] == "raster":
        gap = int(round(1.0 / g.rx))
        flip = False
        for I, J in line_indices(g, "x", step):
            runs = [(a, b) for a, b in runs_of(flat[I, J], gap, 1)
                    if (b - a) * g.rx >= 1.0]
            if flip:
                runs = runs[::-1]
            for a, b in runs:
                Ii, Jj = I[a:b + 1], J[a:b + 1]
                if flip:
                    Ii, Jj = Ii[::-1], Jj[::-1]
                Z = comp[Ii, Jj]
                polys.append(make_poly(g, Ii, Jj, Z, -1e9, float(Z[0]) + m["clearance"], m["tol"]))
            if runs:
                flip = not flip
        progress(0.95, "Schlichten: flache Bereiche …")
    return link_polys(polys, g, comp, 2.5 * step + s["f_dia"])


def finishing_contour(grid0, s, m, progress, tool):
    """Konturparallel schlichten: geschlossene Ringbahnen im Bahnabstand parallel
    zum Umriss (Grundform bzw. Rechteck), von außen nach innen; Z folgt der
    werkzeugkorrigierten Reliefoberfläche."""
    if grid0.mask is None:
        g = padded_grid(grid0, 3 * max(grid0.rx, grid0.ry))
        top = 0.0                                  # nur innerhalb des Rechtecks
    else:
        band = groove_width(s)
        g, _ = cam_grid(grid0, band, band / 2)
        top = band                                 # inkl. Ringnut
    comp = compensate(g, tool, 0.0, lambda f, t: progress(0.3 * f, t))
    sd = signed_distance(g.mask, g.rx, g.ry)
    step = s["f_stepover"]
    levels = []
    lv = top
    while lv > float(sd.min()):
        levels.append(lv)
        lv -= step
    polys = []
    pos = None
    for n, lv in enumerate(levels):
        loops = marching_loops(sd - lv)
        while loops:
            if pos is None:
                k, idx = 0, 0
            else:
                best = None
                for li, L in enumerate(loops):
                    d2 = (L[:, 0] - pos[0]) ** 2 + (L[:, 1] - pos[1]) ** 2
                    j = int(np.argmin(d2))
                    if best is None or d2[j] < best[0]:
                        best = (d2[j], li, j)
                _, k, idx = best
            L = np.roll(loops.pop(k), -idx, axis=0)
            x = L[:, 1] * g.rx - g.ox
            y = (g.ny - 1 - L[:, 0]) * g.ry - g.oy
            area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
            if area > 0:                           # einheitlich im Uhrzeigersinn
                L = np.vstack((L[:1], L[1:][::-1]))
                x = L[:, 1] * g.rx - g.ox
                y = (g.ny - 1 - L[:, 0]) * g.ry - g.oy
            L = np.vstack((L, L[:1]))
            x, y = np.append(x, x[0]), np.append(y, y[0])
            z = loop_z(comp, L)
            per = np.hypot(np.diff(x), np.diff(y)).sum()
            if per < 0.5 * step:
                continue
            pts = simplify3d(np.column_stack((x, y, z)), max(0.5 * m["tol"], 0.002))
            pts = lift_to_surface(pts, g, comp)
            ij = (int(round(L[0, 0])), int(round(L[0, 1])))
            polys.append(Poly(pts, ij, ij, -1e9, float(z[0]) + m["clearance"]))
            pos = (L[0, 0], L[0, 1])
        if n % 5 == 0:
            progress(0.3 + 0.7 * n / len(levels), "Schlichten konturparallel …")
    return link_polys(polys, g, comp, 2.5 * step + s["f_dia"])


def finishing_paths(grid, s, m, progress):
    tool = {"type": s["f_tool"], "dia": s["f_dia"], "angle": s["f_angle"]}
    if s["f_dir"] == "contour":
        return finishing_contour(grid, s, m, progress, tool)
    if s["f_dir"] == "waterline":
        return finishing_waterline(grid, s, m, progress, tool)
    progress(0.0, "Schlichten: Werkzeugkorrektur …")
    grid, allowed = cam_grid(grid, groove_width(s), groove_width(s) / 2)
    comp = compensate(grid, tool, 0.0, lambda f, t: progress(0.4 * f, t))
    result = []
    dirs = directions(s["f_dir"])
    for dn, d in enumerate(dirs):
        lines = line_indices(grid, d, s["f_stepover"])
        polys = []
        for k, (I, J) in enumerate(lines):
            rev = s["f_zigzag"] and k % 2 == 1
            if allowed is None:
                segs = [(0, len(I) - 1)]
            else:
                segs = runs_of(allowed[I, J], 0, 0)
            if rev:
                segs = segs[::-1]
            for a, b in segs:
                Ii, Jj = I[a:b + 1], J[a:b + 1]
                if rev:
                    Ii, Jj = Ii[::-1], Jj[::-1]
                Z = comp[Ii, Jj]
                polys.append(make_poly(grid, Ii, Jj, Z, -1e9,
                                       float(Z[0]) + m["clearance"], m["tol"]))
            if k % 20 == 0:
                progress(0.4 + 0.6 * (dn + k / len(lines)) / len(dirs),
                         "Schlichten: Bahnen …")
        result.extend(link_polys(polys, grid, comp,
                                 max(3.0 * s["f_stepover"], 2.0 * s["f_dia"]) + 1e-6
                                 if s["f_zigzag"] else 0))
    return result


def roughing_paths(grid, s, m, progress):
    tool = {"type": s["r_tool"], "dia": s["r_dia"], "angle": 90.0}
    progress(0.0, "Schruppen: Werkzeugkorrektur …")
    grid, allowed = cam_grid(grid, groove_width(s), groove_width(s) / 2)
    comp = compensate(grid, tool, max(0.0, s["r_allow"]), lambda f, t: progress(0.3 * f, t))
    zbot = float(comp.min())
    levels = []
    k = 1
    while zbot < -1e-6:
        lv = -k * s["r_stepdown"]
        if lv <= zbot:
            levels.append(zbot)
            break
        levels.append(lv)
        k += 1
    D = s["r_dia"]
    res = min(grid.rx, grid.ry)
    gap_px = int(D / res)
    ext_px = int(0.5 * D / res) + 1
    result = []
    prev = 0.0
    dirs = directions(s["r_dir"])
    total = max(1, len(levels) * len(dirs))
    step = 0
    for level in levels:
        for d in dirs:
            lines = line_indices(grid, d, s["r_stepover"])
            polys = []
            flip = False
            for I, J in lines:
                c = comp[I, J]
                t = np.maximum(c, level)
                mask = t < prev - 1e-4
                if allowed is not None:
                    mask &= allowed[I, J]
                if not mask.any():
                    continue
                segs = runs_of(mask, gap_px, ext_px)
                rev = s["r_zigzag"] and flip
                if rev:
                    segs = segs[::-1]
                for a, b in segs:
                    Ii, Jj, Zz = I[a:b + 1], J[a:b + 1], t[a:b + 1]
                    if rev:
                        Ii, Jj, Zz = Ii[::-1], Jj[::-1], Zz[::-1]
                    appr = max(prev, float(Zz[0])) + m["clearance"]
                    polys.append(make_poly(grid, Ii, Jj, Zz, level, appr, m["tol"]))
                if s["r_zigzag"]:
                    flip = not flip
            result.extend(link_polys(polys, grid, comp,
                                     2.0 * D if s["r_zigzag"] else 0))
            step += 1
            progress(0.3 + 0.7 * step / total,
                     "Schruppen: Ebene %.2f mm …" % level)
        prev = level
    return result


# ---------------------------------------------------------------------------
#  Ausgabe
# ---------------------------------------------------------------------------

def fmt(v):
    s = "%.4f" % v
    s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


_ASCII = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe",
                        "Ü": "Ue", "ß": "ss", "–": "-", "°": "Grad", "×": "x"})


def to_ascii(text):
    return text.translate(_ASCII).encode("ascii", "replace").decode("ascii")


def tool_desc(kind, dia, angle=None):
    names = {"flat": "Schaftfräser", "ball": "Kugelfräser", "vbit": "V-Fräser"}
    d = "%s D%s" % (names.get(kind, kind), fmt(dia))
    if kind == "vbit" and angle:
        d += " %s°" % fmt(angle)
    return d


def estimate_minutes(op, m, safe):
    feed_len = plunge_len = rapid_len = 0.0
    last = None
    for p in op["polys"]:
        pts = p.pts
        if last is not None:
            rapid_len += abs(safe - last[2]) + math.hypot(*(pts[0, :2] - last[:2]))
        rapid_len += safe - min(p.approach, safe)
        plunge_len += max(0.0, min(p.approach, safe) - pts[0, 2])
        feed_len += float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        last = pts[-1]
    return (feed_len / op["feed"] + plunge_len / op["plunge"]
            + rapid_len / max(1.0, m["rapid"]))


def write_gcode(path, ops, s, m, grid, src_name):
    zoff = (s["depth"] + s["base"]) if s["zzero"] == "bottom" else 0.0
    safe = m["safe_z"]
    L = []
    w = L.append
    w("(%s – Relief aus %s)" % (APP_NAME, os.path.basename(src_name or "?")))
    w("(Erzeugt: %s)" % time.strftime("%Y-%m-%d %H:%M"))
    w("(Reliefgröße: X %s x Y %s mm, Tiefe %s mm)" % (fmt(grid.width), fmt(grid.height), fmt(s["depth"])))
    w("(Nullpunkt XY: %s)" % ("Bildmitte" if s["origin"] == "center" else "unten links"))
    w("(Nullpunkt Z: %s)" % ("Werkstückunterseite, Oberfläche = Z%s" % fmt(zoff)
                             if s["zzero"] == "bottom" else "Werkstückoberfläche"))
    w("(Bereich X %s .. %s  Y %s .. %s)" % (fmt(-grid.ox), fmt(grid.width - grid.ox),
                                         fmt(-grid.oy), fmt(grid.height - grid.oy)))
    total = 0.0
    for op in ops:
        t = estimate_minutes(op, m, safe)
        total += t
        w("(%s: T%d %s, %d Züge, ca. %d min)" % (op["name"], op["tool_no"], op["tool"],
                                                 len(op["polys"]), round(t)))
    w("(Geschätzte Gesamtzeit: ca. %d min)" % round(total))
    w("G21 (mm)")
    w("G90 G94 G17 G40 G49 G80")
    w("G64 P%s" % fmt(m["g64"]))
    w("G0 Z%s" % fmt(safe + zoff))
    for op in ops:
        w("")
        w("(===== %s: %s =====)" % (op["name"], op["tool"]))
        w("M5")
        w("T%d M6" % op["tool_no"])
        if m["g43"]:
            w("G43 H%d" % op["tool_no"])
        w("G0 Z%s" % fmt(safe + zoff))
        w("S%d M3" % op["rpm"])
        if m["coolant"]:
            w("M8")
        if m["dwell"] > 0:
            w("G4 P%s" % fmt(m["dwell"]))
        for p in op["polys"]:
            pts = p.pts
            x0, y0, z0 = pts[0]
            w("G0 X%s Y%s" % (fmt(x0), fmt(y0)))
            appr = min(p.approach, safe)
            if appr < safe - 1e-6:
                w("G0 Z%s" % fmt(appr + zoff))
            w("G1 Z%s F%s" % (fmt(z0 + zoff), fmt(op["plunge"])))
            lx, ly, lz = fmt(x0), fmt(y0), fmt(z0 + zoff)
            cur_f = op["plunge"]
            lzv = z0
            for x, y, z in pts[1:]:
                sx, sy, sz = fmt(x), fmt(y), fmt(z + zoff)
                parts = []
                if sx != lx:
                    parts.append("X" + sx)
                if sy != ly:
                    parts.append("Y" + sy)
                if sz != lz:
                    parts.append("Z" + sz)
                if not parts:
                    continue
                want = op["plunge"] if (sx == lx and sy == ly and z < lzv) else op["feed"]
                if want != cur_f:
                    parts.append("F%s" % fmt(want))
                    cur_f = want
                w("G1 " + " ".join(parts))
                lx, ly, lz = sx, sy, sz
                lzv = z
            w("G0 Z%s" % fmt(safe + zoff))
    w("")
    w("M5")
    if m["coolant"]:
        w("M9")
    w("G0 Z%s" % fmt(safe + zoff))
    if m["home_end"]:
        w("G0 X0 Y0")
    w("M2")
    with open(path, "w", encoding="ascii", errors="replace") as f:
        f.write(to_ascii("\n".join(L)) + "\n")
    return total


def stl_triangle_count(grid, step=1):
    """Anzahl der Dreiecke, die write_stl mit dieser Ausdünnung erzeugt."""
    return write_stl(None, grid, 0.0, step, count_only=True)


def write_stl(path, grid, base, step=1, ascii=False, count_only=False):
    """Geschlossener (wasserdichter) Körper: Relief + Seiten + Boden.
    Bei einer Grundform (Maske) folgen Sockel und Seitenwände deren Umriss."""
    step = max(1, int(step))
    rows = np.unique(np.append(np.arange(0, grid.ny, step), grid.ny - 1))
    cols = np.unique(np.append(np.arange(0, grid.nx, step), grid.nx - 1))
    zt = grid.z[np.ix_(rows, cols)] + grid.depth + base
    X, Y = np.meshgrid(grid.xw(cols), grid.yw(rows))
    V = np.dstack((X, Y, zt))
    if grid.mask is None:
        M = np.ones(zt.shape, bool)
    else:
        M = grid.mask[np.ix_(rows, cols)]
    ny, nx = zt.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    ia, ib, ic, id_ = idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]
    ma, mb, mc, md = M[:-1, :-1], M[1:, :-1], M[:-1, 1:], M[1:, 1:]
    # Diagonale je Zelle so wählen, dass bei 3 inneren Ecken das Dreieck entsteht
    alt = (ma & md) & (mb ^ mc)
    t1 = np.where(alt[..., None], np.stack((ia, ib, id_), -1), np.stack((ia, ib, ic), -1))
    t2 = np.where(alt[..., None], np.stack((ia, id_, ic), -1), np.stack((ic, ib, id_), -1))
    Mf = M.ravel()
    F = np.concatenate((t1.reshape(-1, 3), t2.reshape(-1, 3)))
    F = F[Mf[F].all(axis=1)]
    Vf = V.reshape(-1, 3).copy()
    # Randkanten = Kanten, die nur in einem Dreieck vorkommen -> Seitenwand
    E = np.concatenate((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))
    key = np.minimum(E[:, 0], E[:, 1]) * (ny * nx) + np.maximum(E[:, 0], E[:, 1])
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    B = E[cnt[inv] == 1]
    if count_only:
        return 2 * len(F) + 2 * len(B)        # Ober- + Unterseite + Seitenwand
    sd = grid_sd(grid)
    outline = getattr(grid, "outline", None)
    if outline is not None and len(B):
        # exakte Form bekannt (Kreis, Ellipse, DXF): Randpunkte auf die Kontur projizieren
        bi = np.unique(B)
        P = Vf[bi, :2] + np.array([grid.ox, grid.oy])          # lokal
        A = np.vstack([L for L in outline])
        Bp = np.vstack([np.roll(L, -1, axis=0) for L in outline])
        AB = Bp - A
        ab2 = np.maximum((AB ** 2).sum(1), 1e-18)
        best = np.full(len(P), np.inf)
        proj = P.copy()
        for k in range(0, len(P), 2000):
            p = P[k:k + 2000, None, :]
            t = np.clip(((p - A) * AB).sum(2) / ab2, 0, 1)
            q = A + t[..., None] * AB
            d2 = ((p - q) ** 2).sum(2)
            j = np.argmin(d2, axis=1)
            best[k:k + 2000] = d2[np.arange(len(j)), j]
            proj[k:k + 2000] = q[np.arange(len(j)), j]
        lim = 1.0 * max(grid.rx, grid.ry) * step
        dxy = proj - P
        dl = np.hypot(dxy[:, 0], dxy[:, 1])
        f = np.minimum(1.0, lim / np.maximum(dl, 1e-12))[:, None]
        Vf[bi, :2] += dxy * f
    elif sd is not None and len(B):
        # Randpunkte auf den geglätteten Umriss schieben -> glatte Seitenwand
        # statt Pixeltreppe (je max. eine Rasterweite)
        bi = np.unique(B)
        gi, gj = np.gradient(sd, grid.ry, grid.rx)
        x, y = Vf[bi, 0].copy(), Vf[bi, 1].copy()
        lim = 1.0 * max(grid.rx, grid.ry) * step
        for _ in range(3):
            fi, fj = grid.to_index(x, y)
            d, _ = _bilinear(sd, fi, fj, 0.0)
            dgi, _ = _bilinear(gi, fi, fj, 0.0)
            dgj, _ = _bilinear(gj, fi, fj, 0.0)
            gx, gy = dgj, -dgi
            gn = np.maximum(np.hypot(gx, gy), 1e-9)
            x = x - d * gx / gn
            y = y - d * gy / gn
        dx, dy = x - Vf[bi, 0], y - Vf[bi, 1]
        dl = np.hypot(dx, dy)
        f = np.minimum(1.0, lim / np.maximum(dl, 1e-12))
        Vf[bi, 0] += dx * f
        Vf[bi, 1] += dy * f
    Vb = Vf.copy()
    Vb[:, 2] = 0.0
    tris = [Vf[F], Vb[F[:, ::-1]]]
    P, Q = Vf[B[:, 0]], Vf[B[:, 1]]
    Pb, Qb = Vb[B[:, 0]], Vb[B[:, 1]]
    tris.append(np.stack((Pb, Qb, Q), axis=1))
    tris.append(np.stack((Pb, Q, P), axis=1))
    T = np.concatenate(tris).astype(np.float32)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 0, n / np.where(ln > 0, ln, 1), 0)
    dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
    data = np.zeros(len(T), dtype=dt)
    data["n"] = n
    data["v"] = T
    if ascii:
        # Text-STL: größer, wird aber von praktisch jedem Programm gelesen
        rows = np.hstack((n, T.reshape(-1, 9))).astype(np.float64)
        fmt_facet = ("facet normal %.6e %.6e %.6e\n outer loop\n"
                     "  vertex %.6e %.6e %.6e\n  vertex %.6e %.6e %.6e\n"
                     "  vertex %.6e %.6e %.6e\n endloop\nendfacet\n")
        with open(path, "w", encoding="ascii") as f:
            f.write("solid relief\n")
            for k in range(0, len(rows), 20000):
                f.write("".join(fmt_facet % tuple(r) for r in rows[k:k + 20000]))
            f.write("endsolid relief\n")
        return len(T)
    with open(path, "wb") as f:
        hdr = b"binary STL - ReliefCNC"
        f.write(hdr.ljust(80, b" "))
        f.write(np.uint32(len(T)).tobytes())
        f.write(data.tobytes())
    return len(T)


# ---------------------------------------------------------------------------
#  Einstellungen
# ---------------------------------------------------------------------------
# (key, label, typ, default, min, max, step, digits)  typ: num|int|bool|combo
TOOLS_R = [("flat", "Schaftfräser"), ("ball", "Kugelfräser")]
TOOLS_F = [("ball", "Kugelfräser"), ("flat", "Schaftfräser"), ("vbit", "V-Fräser (Gravierstichel)")]
DIRS = [("x", "X-Richtung"), ("y", "Y-Richtung"), ("xy", "Kreuzweise (X + Y)")]
DIRS_F = DIRS + [("waterline", "Höhenlinien (Reliefkonturen)"),
                 ("contour", "Umrissparallel")]

PAGES = [
    ("Relief", [
        ("_h", "Größe / Skalierung"),
        ("width", "Breite X [mm]", "num", 100.0, 1, 5000, 1, 2),
        ("height", "Höhe Y [mm]", "num", 100.0, 1, 5000, 1, 2),
        ("lock", "Seitenverhältnis beibehalten", "bool", True),
        ("scale", "Skalierung [%] (bezogen auf 0,1 mm/Pixel)", "action"),
        ("res", "Rasterauflösung [mm]", "num", 0.2, 0.01, 5, 0.05, 3),
        ("_h", "Höhe"),
        ("depth", "Relieftiefe [mm]", "num", 5.0, 0.1, 200, 0.5, 2),
        ("base", "Sockeldicke [mm] (STL / Z-Null unten)", "num", 3.0, 0, 200, 0.5, 2),
        ("invert", "Invertieren (dunkel = hoch)", "bool", False),
        ("normalize", "Kontrast normalisieren", "bool", True),
        ("gamma", "Gamma", "num", 1.0, 0.1, 5, 0.1, 2),
        ("_h", "Glättung (gegen Spitzen)"),
        ("median", "Entrauschen (Median) [mm]", "num", 0.0, 0, 10, 0.1, 2),
        ("blur", "Weichzeichnen (Gauß) [mm]", "num", 0.0, 0, 20, 0.1, 2),
        ("slope", "Max. Flankenwinkel [°] (0 = aus)", "num", 0.0, 0, 89, 5, 0),
        ("slope_mode", "Flanken abflachen durch", "combo", "mid",
         [("mid", "Beides (Kanten bleiben)"),
          ("cut", "Abtragen"),
          ("add", "Auffüllen")]),
        ("mirror", "Horizontal spiegeln", "bool", False),
        ("_h", "Grundform / Umriss"),
        ("shape", "Grundform", "combo", "rect",
         [("rect", "Rechteck (ganzes Bild)"), ("ellipse", "Ellipse (ins Bild)"),
          ("circle", "Kreis (Ø frei)"), ("white", "Weißer Hintergrund weg"),
          ("alpha", "Aus Transparenz"), ("dxf", "Aus DXF-Datei")]),
        ("dxf_file", "DXF-Datei", "file", ""),
        ("dxf_scale", "DXF-Maßstab [%]", "num", 100.0, 1, 10000, 5, 1),
        ("circle_d", "Kreis-Ø [mm] (0 = automatisch)", "num", 0.0, 0, 5000, 1, 2),
        ("img_dx", "Bild versetzen X [mm]", "num", 0.0, -2500, 2500, 0.5, 2),
        ("img_dy", "Bild versetzen Y [mm]", "num", 0.0, -2500, 2500, 0.5, 2),
        ("bg_thresh", "Schwelle weißer Hintergrund", "num", 0.92, 0.5, 1.0, 0.01, 2),
        ("bg_holes", "Innere weiße/transparente Flächen als Loch", "bool", True),
        ("bg_hole_pct", "Loch-Mindestgröße [% der Fläche]", "num", 0.2, 0.001, 50, 0.05, 3),
        ("shrink", "Umriss verkleinern [mm]", "num", 0.3, 0, 20, 0.1, 2),
        ("_h", "Nullpunkt"),
        ("origin", "Nullpunkt XY", "combo", "ll", [("ll", "Unten links"), ("center", "Mitte")]),
        ("zzero", "Nullpunkt Z", "combo", "top", [("top", "Werkstückoberfläche"),
                                                  ("bottom", "Werkstückunterseite")]),
    ]),
    ("Schruppen", [
        ("r_enable", "Schruppen aktiv", "bool", True),
        ("_h", "Werkzeug"),
        ("r_tool", "Werkzeugtyp", "combo", "flat", TOOLS_R),
        ("r_dia", "Durchmesser [mm]", "num", 6.0, 0.1, 50, 0.5, 2),
        ("r_toolno", "Werkzeugnummer T", "int", 1, 1, 999, 1, 0),
        ("_h", "Strategie"),
        ("r_dir", "Richtung", "combo", "x", DIRS),
        ("r_zigzag", "Zickzack (gleich- und gegenlauf)", "bool", True),
        ("r_stepdown", "Zustellung Z [mm]", "num", 1.5, 0.05, 50, 0.1, 2),
        ("r_stepover", "Bahnabstand [mm]", "num", 2.5, 0.05, 50, 0.1, 2),
        ("r_allow", "Aufmaß [mm]", "num", 0.4, 0, 10, 0.05, 2),
        ("_h", "Technologie"),
        ("r_rpm", "Drehzahl [1/min]", "int", 18000, 0, 100000, 500, 0),
        ("r_feed", "Vorschub [mm/min]", "num", 1200, 1, 50000, 50, 0),
        ("r_plunge", "Eintauchvorschub [mm/min]", "num", 300, 1, 50000, 50, 0),
    ]),
    ("Schlichten", [
        ("f_enable", "Schlichten aktiv", "bool", True),
        ("_h", "Werkzeug"),
        ("f_tool", "Werkzeugtyp", "combo", "ball", TOOLS_F),
        ("f_dia", "Durchmesser [mm]", "num", 3.0, 0.1, 50, 0.5, 2),
        ("f_angle", "Spitzenwinkel V-Fräser [°]", "num", 60.0, 5, 170, 5, 1),
        ("f_toolno", "Werkzeugnummer T", "int", 2, 1, 999, 1, 0),
        ("_h", "Strategie"),
        ("f_dir", "Richtung / Strategie", "combo", "xy", DIRS_F),
        ("f_zigzag", "Zickzack (gleich- und gegenlauf)", "bool", True),
        ("f_stepover", "Bahnabstand [mm]", "num", 0.3, 0.01, 20, 0.05, 3),
        ("f_zstep", "Höhenabstand Höhenlinien [mm]", "num", 0.1, 0.01, 5, 0.01, 3),
        ("f_flat", "Flache Bereiche", "combo", "raster",
         [("raster", "Raster (X)"), ("contour", "Umrissparallel"), ("none", "Nicht bearbeiten")]),
        ("_h", "Technologie"),
        ("f_rpm", "Drehzahl [1/min]", "int", 20000, 0, 100000, 500, 0),
        ("f_feed", "Vorschub [mm/min]", "num", 1500, 1, 50000, 50, 0),
        ("f_plunge", "Eintauchvorschub [mm/min]", "num", 400, 1, 50000, 50, 0),
    ]),
    ("Kontur", [
        ("c_enable", "Außenkontur ausschneiden", "bool", False),
        ("_h", "Werkzeug"),
        ("c_dia", "Durchmesser Schaftfräser [mm]", "num", 3.0, 0.5, 30, 0.5, 2),
        ("c_toolno", "Werkzeugnummer T", "int", 3, 1, 999, 1, 0),
        ("_h", "Strategie"),
        ("c_dir", "Fräsrichtung", "combo", "climb", [("climb", "Gleichlauf"), ("conv", "Gegenlauf")]),
        ("c_stepdown", "Zustellung Z [mm]", "num", 1.0, 0.05, 20, 0.1, 2),
        ("c_through", "Durchstich [mm]", "num", 0.3, 0, 5, 0.1, 2),
        ("c_offset", "Aufmaß zur Kontur [mm]", "num", 0.0, -5, 10, 0.1, 2),
        ("_h", "Haltestege"),
        ("c_tabs", "Anzahl (0 = keine)", "int", 4, 0, 20, 1, 0),
        ("c_tab_w", "Breite [mm]", "num", 4.0, 0.5, 50, 0.5, 2),
        ("c_tab_h", "Höhe ab Unterseite [mm]", "num", 1.0, 0.1, 50, 0.1, 2),
        ("_h", "Technologie"),
        ("c_rpm", "Drehzahl [1/min]", "int", 18000, 0, 100000, 500, 0),
        ("c_feed", "Vorschub [mm/min]", "num", 800, 1, 50000, 50, 0),
        ("c_plunge", "Eintauchvorschub [mm/min]", "num", 200, 1, 50000, 50, 0),
    ]),
    ("Maschine", [
        ("_h", "Bewegungen"),
        ("safe_z", "Sicherheitshöhe über Oberfläche [mm]", "num", 5.0, 0.5, 200, 0.5, 2),
        ("clearance", "Anfahrabstand vor Eintauchen [mm]", "num", 1.0, 0.1, 50, 0.1, 2),
        ("rapid", "Eilgang für Zeitschätzung [mm/min]", "num", 3000, 100, 50000, 100, 0),
        ("_h", "Genauigkeit"),
        ("tol", "Toleranz Punktreduktion [mm]", "num", 0.01, 0.0, 1, 0.005, 3),
        ("g64", "Bahnsteuerung G64 P [mm]", "num", 0.02, 0.0, 1, 0.005, 3),
        ("_h", "LinuxCNC"),
        ("g43", "Werkzeuglängenkorrektur G43 Hn", "bool", True),
        ("coolant", "Kühlung M8/M9", "bool", False),
        ("dwell", "Wartezeit Spindelhochlauf [s]", "num", 2.0, 0, 30, 0.5, 1),
        ("home_end", "Am Ende auf X0 Y0 fahren", "bool", True),
    ]),
]

RELIEF_KEYS = {"shape", "bg_thresh", "bg_holes", "bg_hole_pct", "shrink", "circle_d", "img_dx", "img_dy", "dxf_file", "dxf_scale",
               "width", "height", "res", "depth", "invert", "normalize", "gamma",
               "blur", "mirror", "origin", "median", "slope", "slope_mode"}
MACHINE_KEYS = ("safe_z", "clearance", "tol", "rapid", "g64", "g43",
                "coolant", "dwell", "home_end")


# Einstellungen ohne Feld in den Reitern (werden in Dialogen bearbeitet)
HIDDEN_DEFAULTS = {"stl_step": 1, "stl_ascii": False}


def defaults():
    d = dict(HIDDEN_DEFAULTS)
    for _, items in PAGES:
        for it in items:
            if it[0] != "_h" and it[2] != "action":
                d[it[0]] = it[3]
    return d


# ---------------------------------------------------------------------------
#  GUI
# ---------------------------------------------------------------------------

class ReliefApp(Gtk.Window):

    def __init__(self, initial=None):
        super().__init__(title=APP_NAME)
        self.set_default_size(1250, 820)
        self.connect("delete-event", self.on_quit)

        self.gray = None
        self.alpha = None
        self.color = None
        self.src_path = None
        self.project_path = None
        self.grid = None
        self.grid_version = 0
        self.shade = None
        self.grads = None
        self.cam = dict(az=-25.0, el=40.0, zoom=1.0, pan=[0.0, 0.0])
        self.drag = None
        self.r3d_cache = (None, None)
        self.pix_cache = {}
        self.paths = {}          # "rough"/"finish" -> (key, op)
        self.widgets = {}
        self.busy = False
        self.cancel = False
        self._suspend = False
        self._rebuild_id = None

        self.settings = defaults()
        self.settings.update(self.load_config())

        hb = Gtk.HeaderBar(show_close_button=True, title=APP_NAME)
        self.set_titlebar(hb)
        b_open = Gtk.Button(label="Bild öffnen …")
        b_open.connect("clicked", self.on_open)
        proj = Gtk.MenuButton(label="Projekt ▾")
        pmenu = Gtk.Menu()
        accel = Gtk.AccelGroup()
        self.add_accel_group(accel)
        for lbl, cb, key in (("Neues Projekt", self.on_project_new, "n"),
                             ("Projekt öffnen …", self.on_project_open, "o"),
                             ("Projekt speichern", self.on_project_save, "s"),
                             ("Projekt speichern unter …", self.on_project_save_as, None)):
            mi = Gtk.MenuItem(label=lbl)
            mi.connect("activate", cb)
            if key:
                mi.add_accelerator("activate", accel, Gdk.keyval_from_name(key),
                                   Gdk.ModifierType.CONTROL_MASK, Gtk.AccelFlags.VISIBLE)
            pmenu.append(mi)
        pmenu.show_all()
        proj.set_popup(pmenu)
        hb.pack_start(proj)
        hb.pack_start(b_open)
        self.b_calc = Gtk.Button(label="Werkzeugwege berechnen")
        self.b_calc.connect("clicked", self.on_calc)
        hb.pack_start(self.b_calc)

        exp = Gtk.MenuButton(label="Exportieren ▾")
        menu = Gtk.Menu()
        for lbl, kind in (("STL-Datei …", "stl"),
                          ("G-Code Schruppen …", "rough"),
                          ("G-Code Schlichten …", "finish"),
                          ("G-Code Kontur …", "contour"),
                          ("G-Code komplett (mit Werkzeugwechsel) …", "both")):
            mi = Gtk.MenuItem(label=lbl)
            mi.connect("activate", self.on_export, kind)
            menu.append(mi)
        menu.show_all()
        exp.set_popup(menu)
        hb.pack_end(exp)
        self.exp_button = exp

        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        root.pack_start(paned, True, True, 0)
        self.add(root)

        nb = Gtk.Notebook()
        nb.set_size_request(380, -1)
        for title, items in PAGES:
            nb.append_page(self.build_page(items), Gtk.Label(label=title))
        paned.pack1(nb, False, False)

        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        bar = Gtk.Box(spacing=8, margin=4)
        bar.set_spacing(6)
        self.view_combo = Gtk.ComboBoxText()
        for vid, lbl in (("3d", "3D-Ansicht"), ("shade", "Schattiert (2D)"),
                         ("height", "Höhenbild"), ("orig", "Originalbild")):
            self.view_combo.append(vid, lbl)
        self.view_combo.set_active_id("3d")
        self.view_combo.connect("changed", self.on_view_changed)
        bar.pack_start(self.view_combo, False, False, 0)
        self.zscale_box = Gtk.Box(spacing=4)
        self.zscale_box.pack_start(Gtk.Label(label="Z ×"), False, False, 0)
        self.zscale = Gtk.SpinButton.new_with_range(0.5, 20, 0.5)
        self.zscale.set_digits(1)
        self.zscale.set_value(1.0)
        self.zscale.set_tooltip_text("Nur für die 3D-Ansicht – STL und G-Code bleiben maßstäblich")
        self.zscale.connect("value-changed", lambda *_: self.area.queue_draw())
        self.zscale_box.pack_start(self.zscale, False, False, 0)
        bar.pack_start(self.zscale_box, False, False, 0)
        self.chk_rough = Gtk.Switch()
        self.chk_finish = Gtk.Switch()
        self.chk_contour = Gtk.Switch()
        self.chk_rapid = Gtk.Switch()
        for c, lbl in ((self.chk_rough, "Schruppen"), (self.chk_finish, "Schlichten"),
                       (self.chk_contour, "Kontur"), (self.chk_rapid, "Eilgänge")):
            c.set_active(c is not self.chk_rapid)
            c.set_valign(Gtk.Align.CENTER)
            c.connect("notify::active", lambda *_: self.area.queue_draw())
            bx = Gtk.Box(spacing=4)
            bx.pack_start(c, False, False, 0)
            bx.pack_start(Gtk.Label(label=lbl), False, False, 0)
            bar.pack_start(bx, False, False, 0)
        right.pack_start(bar, False, False, 0)

        self.area = Gtk.DrawingArea()
        self.area.set_size_request(400, 400)
        self.area.add_events(Gdk.EventMask.POINTER_MOTION_MASK |
                             Gdk.EventMask.BUTTON_PRESS_MASK |
                             Gdk.EventMask.BUTTON_RELEASE_MASK |
                             Gdk.EventMask.SCROLL_MASK |
                             Gdk.EventMask.SMOOTH_SCROLL_MASK)
        self.area.connect("draw", self.on_draw)
        self.area.connect("motion-notify-event", self.on_motion)
        self.area.connect("button-press-event", self.on_press)
        self.area.connect("button-release-event", self.on_release)
        self.area.connect("scroll-event", self.on_scroll)
        right.pack_start(self.area, True, True, 0)
        paned.pack2(right, True, False)

        sb = Gtk.Box(spacing=8, margin=4)
        self.status = Gtk.Label(label="Bitte ein Bild öffnen.", xalign=0)
        self.status.set_ellipsize(3)
        sb.pack_start(self.status, True, True, 0)
        self.coord = Gtk.Label(label="")
        sb.pack_start(self.coord, False, False, 0)
        self.progress = Gtk.ProgressBar()
        self.progress.set_size_request(200, -1)
        self.progress.set_valign(Gtk.Align.CENTER)
        sb.pack_start(self.progress, False, False, 0)
        self.b_cancel = Gtk.Button(label="Abbrechen")
        self.b_cancel.set_sensitive(False)
        self.b_cancel.connect("clicked", self.on_cancel)
        sb.pack_start(self.b_cancel, False, False, 0)
        root.pack_start(sb, False, False, 0)

        tips = {
            "slope": "Verändert die Reliefform: Keine Flanke wird steiler als dieser Winkel.\n"
                     "Nadeln und senkrechte Wände werden zu schrägen Flanken (druck- und fräsbar).\n"
                     "0 = aus. Hat nichts mit dem Fräsweg zu tun.",
            "slope_mode": "Wie die zu steilen Flanken abgeflacht werden:\n"
                          "Beides: halb abtragen, halb auffüllen - Kanten bleiben an ihrem Platz.\n"
                          "Abtragen: Erhebungen werden niedriger/schmaler (nie mehr Material).\n"
                          "Auffüllen: Vertiefungen werden flacher/schmaler (nie weniger Material).",
            "f_dir": "X / Y / Kreuzweise: gerade Rasterbahnen.\n"
                     "Höhenlinien: folgt den Formen im Relief (Kanten, Räder, Scheiben …)\n"
                     "in Z-Stufen; flache Flächen werden zusätzlich gerastert.\n"
                     "Umrissparallel: Ringbahnen parallel zum äußeren Umriss.",
            "f_zstep": "Z-Abstand zwischen zwei Höhenlinien. Kleiner = feiner, aber länger.",
            "bg_holes": "Weiße Flächen, die ganz vom Motiv umschlossen sind (z. B. das Loch einer\n"
                        "Anhänger-Lasche), werden ebenfalls entfernt und damit zu Löchern.\n"
                        "Kleinere Flächen als die Mindestgröße (z. B. weiße Schrift) bleiben erhalten.\n"
                        "Die Mindestgröße ist ein Anteil an der Werkstückfläche und hängt daher\n"
                        "nicht von der eingestellten Größe ab.",
            "circle_d": "Durchmesser des runden Sockels. 0 = so groß, dass das ganze Bild hineinpasst.",
        }
        for k, t in tips.items():
            if k in self.widgets:
                self.widgets[k][0].set_tooltip_text(t)
        self.update_sensitivity()
        self.show_all()
        if initial:
            if initial.lower().endswith(".rcnc"):
                self.load_project(initial)
            else:
                self.open_image(initial)

    # ---------- Einstellungsseiten ----------
    @staticmethod
    def field_label(text):
        lbl = Gtk.Label(label=text, xalign=0)
        lbl.set_line_wrap(True)
        lbl.set_max_width_chars(24)
        return lbl

    def build_page(self, items):
        grid = Gtk.Grid(column_spacing=10, row_spacing=6, margin=10)
        row = 0
        for it in items:
            key = it[0]
            if key == "_h":
                lbl = Gtk.Label(xalign=0)
                lbl.set_markup("<b>%s</b>" % GLib.markup_escape_text(it[1]))
                lbl.set_margin_top(6 if row else 0)
                grid.attach(lbl, 0, row, 2, 1)
                row += 1
                continue
            label, typ = it[1], it[2]
            if typ == "bool":
                w = Gtk.Switch()
                w.set_active(bool(self.settings[key]))
                w.set_halign(Gtk.Align.START)
                w.set_valign(Gtk.Align.CENTER)
                w.connect("notify::active", lambda sw, _p, k=key: self.on_setting(sw, k))
                grid.attach(self.field_label(label), 0, row, 1, 1)
                grid.attach(w, 1, row, 1, 1)
            elif typ == "action":
                box = Gtk.Box(spacing=4)
                sp = Gtk.SpinButton.new_with_range(1, 10000, 5)
                sp.set_value(100)
                sp.set_digits(1)
                btn = Gtk.Button(label="Anwenden")
                btn.connect("clicked", self.on_scale, sp)
                box.pack_start(sp, True, True, 0)
                box.pack_start(btn, False, False, 0)
                grid.attach(Gtk.Label(label="Skalierung [%]", xalign=0), 0, row, 1, 1)
                grid.attach(box, 1, row, 1, 1)
                self.scale_spin = sp
                w = None
            elif typ == "file":
                w = Gtk.FileChooserButton(title=label, action=Gtk.FileChooserAction.OPEN)
                flt = Gtk.FileFilter()
                flt.set_name("DXF-Dateien")
                flt.add_pattern("*.dxf")
                flt.add_pattern("*.DXF")
                w.add_filter(flt)
                if self.settings[key] and os.path.isfile(self.settings[key]):
                    w.set_filename(self.settings[key])
                w.set_hexpand(True)
                w.connect("file-set", self.on_setting, key)
                grid.attach(self.field_label(label), 0, row, 1, 1)
                grid.attach(w, 1, row, 1, 1)
            elif typ == "combo":
                w = Gtk.ComboBoxText()
                for cid, clbl in it[4]:
                    w.append(cid, clbl)
                w.set_active_id(str(self.settings[key]))
                if w.get_active_id() is None:
                    w.set_active(0)
                w.connect("changed", self.on_setting, key)
                grid.attach(self.field_label(label), 0, row, 1, 1)
                grid.attach(w, 1, row, 1, 1)
            else:
                lo, hi, step, digits = it[4], it[5], it[6], it[7]
                w = Gtk.SpinButton.new_with_range(lo, hi, step)
                w.set_digits(digits)
                w.set_value(float(self.settings[key]))
                w.set_hexpand(True)
                w.set_width_chars(7)
                w.connect("value-changed", self.on_setting, key)
                grid.attach(self.field_label(label), 0, row, 1, 1)
                grid.attach(w, 1, row, 1, 1)
            if w is not None:
                self.widgets[key] = (w, typ)
            row += 1
        sw = Gtk.ScrolledWindow()
        sw.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        sw.add(grid)
        return sw

    def read_widget(self, key):
        w, typ = self.widgets[key]
        if typ == "bool":
            return w.get_active()
        if typ == "combo":
            return w.get_active_id()
        if typ == "file":
            return w.get_filename() or ""
        if typ == "int":
            return int(w.get_value())
        return float(w.get_value())

    def set_widget(self, key, value):
        w, typ = self.widgets[key]
        self._suspend = True
        try:
            if typ == "bool":
                w.set_active(bool(value))
            elif typ == "combo":
                w.set_active_id(str(value))
            elif typ == "file":
                if value:
                    w.set_filename(value)
                else:
                    w.unselect_all()
            else:
                w.set_value(value)
        finally:
            self._suspend = False
        self.settings[key] = self.read_widget(key)

    def aspect(self):
        if self.gray is None:
            return None
        w, h = self.gray.size
        return h / w

    def on_setting(self, widget, key):
        if self._suspend:
            return
        self.settings[key] = self.read_widget(key)
        asp = self.aspect()
        if self.settings["lock"] and asp:
            if key == "width":
                self.set_widget("height", round(self.settings["width"] * asp, 2))
            elif key == "height":
                self.set_widget("width", round(self.settings["height"] / asp, 2))
            elif key == "lock":
                self.set_widget("height", round(self.settings["width"] * asp, 2))
        self.update_sensitivity()
        if key in RELIEF_KEYS or key == "lock":
            self.schedule_rebuild()
        else:
            self.area.queue_draw()

    def on_scale(self, _btn, spin):
        if self.gray is None:
            return
        f = spin.get_value() / 100.0
        w, h = self.gray.size
        self.set_widget("width", round(w * 0.1 * f, 2))
        self.set_widget("height", round(h * 0.1 * f, 2))
        self.schedule_rebuild()

    def update_sensitivity(self):
        s = self.settings
        for k in self.widgets:
            if k.startswith("r_") and k != "r_enable":
                self.widgets[k][0].set_sensitive(s["r_enable"])
            if k.startswith("f_") and k != "f_enable":
                self.widgets[k][0].set_sensitive(s["f_enable"])
            if k.startswith("c_") and k != "c_enable":
                self.widgets[k][0].set_sensitive(s["c_enable"])
        if "f_angle" in self.widgets:
            self.widgets["f_angle"][0].set_sensitive(s["f_enable"] and s["f_tool"] == "vbit")
            self.widgets["f_zigzag"][0].set_sensitive(s["f_enable"] and s["f_dir"] in ("x", "y", "xy"))
            for k in ("f_zstep", "f_flat"):
                self.widgets[k][0].set_sensitive(s["f_enable"] and s["f_dir"] == "waterline")
        if "bg_thresh" in self.widgets:
            self.widgets["bg_thresh"][0].set_sensitive(s["shape"] == "white")
            self.widgets["bg_holes"][0].set_sensitive(s["shape"] in ("white", "alpha"))
            self.widgets["bg_hole_pct"][0].set_sensitive(s["shape"] in ("white", "alpha") and s["bg_holes"])
            self.widgets["shrink"][0].set_sensitive(s["shape"] in ("white", "alpha"))
            self.widgets["circle_d"][0].set_sensitive(s["shape"] == "circle")
            for k in ("img_dx", "img_dy"):
                self.widgets[k][0].set_sensitive(s["shape"] in ("circle", "dxf"))
            for k in ("dxf_file", "dxf_scale"):
                self.widgets[k][0].set_sensitive(s["shape"] == "dxf")
        has = self.grid is not None
        self.b_calc.set_sensitive(has and not self.busy)
        self.exp_button.set_sensitive(has and not self.busy)

    # ---------- Bild laden / Höhenkarte ----------
    def on_open(self, _b):
        dlg = Gtk.FileChooserDialog(title="Bild öffnen", parent=self,
                                    action=Gtk.FileChooserAction.OPEN)
        dlg.add_buttons("_Abbrechen", Gtk.ResponseType.CANCEL,
                        "_Öffnen", Gtk.ResponseType.ACCEPT)
        flt = Gtk.FileFilter()
        flt.set_name("Bilder")
        for ext in ("png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff", "webp", "svg", "svgz",
                    "pgm", "ppm", "pnm"):
            flt.add_pattern("*." + ext)
            flt.add_pattern("*." + ext.upper())
        dlg.add_filter(flt)
        fa = Gtk.FileFilter()
        fa.set_name("Alle Dateien")
        fa.add_pattern("*")
        dlg.add_filter(fa)
        if self.src_path:
            dlg.set_current_folder(os.path.dirname(os.path.abspath(self.src_path)))
        if dlg.run() == Gtk.ResponseType.ACCEPT:
            path = dlg.get_filename()
            dlg.destroy()
            self.open_image(path, new_project=True)
        else:
            dlg.destroy()

    def open_image(self, path, keep_size=False, new_project=False):
        try:
            self.gray, self.alpha = load_image(path)
            self.color = load_color(path)
        except Exception as e:
            self.error("Bild konnte nicht geladen werden:\n%s" % e)
            return
        self.src_path = path
        if new_project:
            # neues Bild = neues Projekt: beim Speichern wird nach dem Namen gefragt,
            # vorgeschlagen wird der Bildname
            self.project_path = None
        self.pix_cache.pop("orig", None)
        self.update_title()
        if self.settings["lock"] and not keep_size:
            self.set_widget("height", round(self.settings["width"] * self.aspect(), 2))
        self.rebuild()

    def schedule_rebuild(self):
        if self.gray is None:
            return
        if self._rebuild_id:
            GLib.source_remove(self._rebuild_id)
        self._rebuild_id = GLib.timeout_add(300, self._rebuild_timeout)

    def _rebuild_timeout(self):
        self._rebuild_id = None
        self.rebuild()
        return False

    def rebuild(self):
        if self._rebuild_id:
            GLib.source_remove(self._rebuild_id)
            self._rebuild_id = None
        if self.gray is None:
            return False
        s = self.settings
        n = (s["width"] / s["res"] + 1) * (s["height"] / s["res"] + 1)
        if n > 25e6:
            self.set_status("Raster zu groß (%.0f Mio. Punkte) – bitte Auflösung vergröbern." % (n / 1e6))
            return False
        try:
            self.grid = build_heightmap(self.gray, s, self.alpha, self.color)
        except Exception as e:
            self.set_status("Fehler: %s" % e)
            return False
        self.grid_version += 1
        self.shade = hillshade(self.grid)
        gy, gx = np.gradient(self.grid.z, self.grid.ry, self.grid.rx)
        self.grads = (gx, -gy)
        self.pix_cache = {}
        self.paths.clear()
        g = self.grid
        self.set_status("Relief %s × %s × %s mm, Raster %d × %d Punkte (%.3f mm)%s"
                        % (fmt(g.width), fmt(g.height), fmt(s["depth"]), g.nx, g.ny,
                           g.rx, "" if ndi else "  –  Hinweis: scipy nicht installiert, Berechnung langsamer"))
        if s["shape"] == "circle":
            self.set_status("Kreis Ø %s mm, Bild %s × %s mm, Tiefe %s mm, Raster %d × %d Punkte"
                            % (fmt(g.width), fmt(s["width"]), fmt(s["height"]), fmt(s["depth"]),
                               g.nx, g.ny))
        if s["shape"] == "dxf":
            try:
                loops, open_left = load_dxf(s["dxf_file"])
                msg = "DXF: %d geschlossene Kontur(en), Form %s × %s mm" % (
                    len(loops), fmt(g.width), fmt(g.height))
                if open_left:
                    msg += " – %d offene Linienzüge ignoriert (nicht geschlossen)" % open_left
                self.set_status(msg)
            except Exception:
                pass
        if s["shape"] in ("white", "alpha") and g.mask is not None:
            self.set_status("Werkstück %s × %s mm (aus Bild %s × %s mm), Tiefe %s mm, Raster %d × %d"
                            % (fmt(g.width), fmt(g.height), fmt(s["width"]), fmt(s["height"]),
                               fmt(s["depth"]), g.nx, g.ny))
        if s["shape"] == "alpha" and self.alpha is None:
            self.set_status("Das Bild hat keine Transparenz – Grundform „Aus Transparenz“ "
                            "wirkt nicht. Tipp: „Weißer Hintergrund weg“ verwenden.")
        elif s["shape"] != "rect" and g.mask is None:
            self.set_status("Kein Umriss gefunden – es wird das ganze Rechteck verwendet.")
        self.update_sensitivity()
        self.area.queue_draw()
        return False

    # ---------- Darstellung ----------
    def display_pixbuf(self, mode):
        if mode in self.pix_cache:
            return self.pix_cache[mode]
        if mode == "orig":
            g = self.grid
            if getattr(g, "src_rgb", None) is not None:
                rgb = g.src_rgb.copy()           # Originalfarben, unverändert
            else:
                a = (g.src * 255).clip(0, 255).astype(np.uint8)
                rgb = np.dstack((a, a, a))
            stp = max(1, int(math.ceil(max(g.nx, g.ny) / 1600.0)))
            rgb = rgb[::stp, ::stp]
        else:
            g = self.grid
            if mode == "height":
                v = (g.z + g.depth) / g.depth
                rgb = (np.dstack((v, v, v)) * 255)
            else:
                v = self.shade
                rgb = np.dstack((v * 255, v * 235, v * 205))
            if g.mask is not None:
                rgb[~g.mask] = (46, 46, 51)
            rgb = rgb.clip(0, 255).astype(np.uint8)
            stp = max(1, int(math.ceil(max(g.nx, g.ny) / 1600.0)))
            rgb = rgb[::stp, ::stp]
        rgb = np.ascontiguousarray(rgb)
        h, w = rgb.shape[:2]
        pb = GdkPixbuf.Pixbuf.new_from_bytes(GLib.Bytes.new(rgb.tobytes()),
                                             GdkPixbuf.Colorspace.RGB, False, 8, w, h, w * 3)
        self.pix_cache[mode] = pb
        return pb

    def view_transform(self):
        a = self.area.get_allocation()
        g = self.grid
        m = 20
        s = min((a.width - 2 * m) / g.width, (a.height - 2 * m) / g.height)
        s = max(s, 1e-6)
        ox = (a.width - g.width * s) / 2
        oy = (a.height - g.height * s) / 2
        return s, ox, oy

    def on_draw(self, widget, cr):
        a = widget.get_allocation()
        cr.set_source_rgb(0.18, 0.18, 0.2)
        cr.paint()
        if self.grid is None:
            cr.set_source_rgb(0.8, 0.8, 0.8)
            cr.select_font_face("Sans", 0, 0)
            cr.set_font_size(18)
            t = "Bild öffnen …"
            ext = cr.text_extents(t)
            cr.move_to((a.width - ext.width) / 2, a.height / 2)
            cr.show_text(t)
            return
        if self.view_combo.get_active_id() == "3d":
            self.draw_3d(cr, a)
            return
        g = self.grid
        s, ox, oy = self.view_transform()
        pb = self.display_pixbuf(self.view_combo.get_active_id() or "shade")
        cr.save()
        cr.translate(ox, oy)
        cr.scale(g.width * s / pb.get_width(), g.height * s / pb.get_height())
        Gdk.cairo_set_source_pixbuf(cr, pb, 0, 0)
        cr.get_source().set_filter(cairo.FILTER_GOOD)
        cr.paint()
        cr.restore()

        def W(x, y):        # Welt -> Bildschirm
            return ox + (x + g.ox) * s, oy + (g.height - (y + g.oy)) * s

        for key, polys, col in self.visible_ops():
            cr.set_line_width(1.5 if key == "contour" else 0.8)
            cr.set_source_rgba(col[0], col[1], col[2], 0.85)
            for p in polys:
                pts = p.pts
                x, y = W(pts[0, 0], pts[0, 1])
                cr.move_to(x, y)
                for px, py in pts[1:, :2]:
                    x, y = W(px, py)
                    cr.line_to(x, y)
                cr.stroke()
        if self.chk_rapid.get_active():
            cr.set_line_width(0.8)
            cr.set_source_rgba(1, 0.2, 0.2, 0.7)
            cr.set_dash([4, 3])
            for a, b in self.rapid_moves():
                cr.move_to(*W(a[0], a[1]))
                cr.line_to(*W(b[0], b[1]))
            cr.stroke()
            cr.set_dash([])
        # Nullpunkt
        x0, y0 = W(0, 0)
        L = 30
        cr.set_line_width(2)
        cr.set_source_rgb(0.9, 0.1, 0.1)
        cr.move_to(x0, y0)
        cr.line_to(x0 + L, y0)
        cr.stroke()
        cr.set_source_rgb(0.1, 0.8, 0.1)
        cr.move_to(x0, y0)
        cr.line_to(x0, y0 - L)
        cr.stroke()
        cr.set_source_rgb(1, 1, 1)
        cr.arc(x0, y0, 3, 0, 2 * math.pi)
        cr.fill()
        cr.set_font_size(11)
        cr.move_to(x0 + L + 3, y0 + 4)
        cr.show_text("X")
        cr.move_to(x0 - 4, y0 - L - 4)
        cr.show_text("Y")

    # ---------- 3D-Ansicht ----------
    def is3d(self):
        return self.view_combo.get_active_id() == "3d"

    def on_view_changed(self, *_):
        self.zscale_box.set_visible(self.is3d())
        self.coord.set_text("")
        self.area.queue_draw()

    def draw_3d(self, cr, a):
        c = self.cam
        f = 2 if self.drag else 1                    # beim Drehen gröber = flüssiger
        W, H = a.width // f, a.height // f
        key = (self.grid_version, self.settings["base"], W, H, c["az"], c["el"], c["zoom"],
               tuple(c["pan"]), self.zscale.get_value())
        if self.r3d_cache[0] != key:
            img = render3d(self.grid, self.settings["base"], W, H, c["az"], c["el"], c["zoom"],
                           (c["pan"][0] / f, c["pan"][1] / f), self.zscale.get_value(), self.grads)
            img = np.ascontiguousarray(img)
            pb = GdkPixbuf.Pixbuf.new_from_bytes(GLib.Bytes.new(img.tobytes()),
                                                 GdkPixbuf.Colorspace.RGB, False, 8,
                                                 W, H, W * 3)
            self.r3d_cache = (key, pb)
        pb = self.r3d_cache[1]
        cr.save()
        cr.scale(f, f)
        Gdk.cairo_set_source_pixbuf(cr, pb, 0, 0)
        cr.paint()
        cr.restore()
        proj = project3d(self.grid, self.settings["base"], a.width, a.height, c["az"], c["el"],
                         c["zoom"], tuple(c["pan"]), self.zscale.get_value())
        self.draw_paths_3d(cr, proj)
        # Nullpunkt mit Achsen
        g = self.grid
        L = 0.15 * min(g.width, g.height)
        x0, y0 = proj(0.0, 0.0, 0.0)
        cr.set_line_width(2)
        for (dx, dy, dz), col, name in (((L, 0, 0), (0.9, 0.1, 0.1), "X"),
                                         ((0, L, 0), (0.1, 0.8, 0.1), "Y"),
                                         ((0, 0, L), (0.2, 0.5, 1.0), "Z")):
            x1, y1 = proj(dx, dy, dz)
            cr.set_source_rgb(*col)
            cr.move_to(x0, y0)
            cr.line_to(x1, y1)
            cr.stroke()
            cr.move_to(x1 + 3, y1 - 3)
            cr.show_text(name)
        cr.set_source_rgba(1, 1, 1, 0.6)
        cr.set_font_size(11)
        cr.move_to(8, a.height - 8)
        cr.show_text("Linke Maustaste: drehen · Rechte/Mittlere: verschieben · Rad: zoomen · "
                     "Doppelklick: zurücksetzen")

    def draw_paths_3d(self, cr, proj):
        """Schrupp-/Schlichtbahnen in der 3D-Ansicht (ohne Verdeckung)."""
        step = 3 if self.drag else 1                 # beim Drehen ausgedünnt
        for key, polys, col in self.visible_ops():
            cr.set_line_width(1.5 if key == "contour" else 0.8)
            cr.set_source_rgba(col[0], col[1], col[2], 0.8)
            for p in polys:
                pts = p.pts[::step] if len(p.pts) > 2 * step else p.pts
                sx, sy = proj(pts[:, 0], pts[:, 1], pts[:, 2])
                cr.move_to(sx[0], sy[0])
                for x, y in zip(sx[1:], sy[1:]):
                    cr.line_to(x, y)
                cr.stroke()
        if self.chk_rapid.get_active():
            safe = self.settings["safe_z"]
            cr.set_line_width(0.8)
            cr.set_source_rgba(1, 0.2, 0.2, 0.7)
            cr.set_dash([4, 3])
            for a, b in self.rapid_moves():
                xs = np.array([a[0], a[0], b[0], b[0]])
                ys = np.array([a[1], a[1], b[1], b[1]])
                zs = np.array([a[2], safe, safe, b[2]])
                sx, sy = proj(xs, ys, zs)
                cr.move_to(sx[0], sy[0])
                for x, y in zip(sx[1:], sy[1:]):
                    cr.line_to(x, y)
            cr.stroke()
            cr.set_dash([])

    OPS = (("rough", (1.0, 0.5, 0.1)), ("finish", (0.2, 0.6, 1.0)),
           ("contour", (0.2, 0.9, 0.3)))

    def computed_ops(self):
        return [(k, self.paths[k][1]["polys"], col) for k, col in self.OPS if k in self.paths]

    def visible_ops(self):
        chk = {"rough": self.chk_rough, "finish": self.chk_finish, "contour": self.chk_contour}
        return [t for t in self.computed_ops() if chk[t[0]].get_active()]

    def rapid_moves(self):
        """Eilgänge aller berechneten Bearbeitungen in Bearbeitungsreihenfolge
        (unabhängig davon, welche Bahnen eingeblendet sind): Liste von
        (Ende vorheriger Zug, Anfahrpunkt nächster Zug)."""
        safe = self.settings["safe_z"]
        moves = []
        last = np.array([0.0, 0.0, safe])
        for _, polys, _ in self.computed_ops():
            for p in polys:
                start = p.pts[0].copy()
                start[2] = min(p.approach, safe)
                moves.append((last, start))
                last = p.pts[-1]
        if self.settings["home_end"]:
            moves.append((last, np.array([0.0, 0.0, safe])))
        return moves

    def on_press(self, _w, ev):
        if not self.is3d() or self.grid is None:
            return
        if ev.type == Gdk.EventType._2BUTTON_PRESS:
            self.cam = dict(az=-25.0, el=40.0, zoom=1.0, pan=[0.0, 0.0])
            self.drag = None
            self.area.queue_draw()
            return
        self.drag = (ev.button, ev.x, ev.y, dict(self.cam, pan=list(self.cam["pan"])))

    def on_release(self, _w, ev):
        if self.drag:
            self.drag = None
            self.area.queue_draw()

    def on_scroll(self, _w, ev):
        if not self.is3d() or self.grid is None:
            return
        if ev.direction == Gdk.ScrollDirection.UP:
            f = 1.15
        elif ev.direction == Gdk.ScrollDirection.DOWN:
            f = 1 / 1.15
        elif ev.direction == Gdk.ScrollDirection.SMOOTH:
            f = 1.15 ** (-ev.delta_y)
        else:
            return
        self.cam["zoom"] = max(0.2, min(30.0, self.cam["zoom"] * f))
        self.area.queue_draw()

    def on_motion(self, _w, ev):
        if self.grid is None:
            return
        if self.is3d():
            if self.drag:
                btn, x0, y0, c0 = self.drag
                dx, dy = ev.x - x0, ev.y - y0
                if btn == 1:
                    self.cam["az"] = (c0["az"] + dx * 0.4) % 360
                    self.cam["el"] = max(5.0, min(90.0, c0["el"] + dy * 0.3))
                else:
                    self.cam["pan"] = [c0["pan"][0] + dx, c0["pan"][1] + dy]
                self.area.queue_draw()
            return
        g = self.grid
        s, ox, oy = self.view_transform()
        x = (ev.x - ox) / s - g.ox
        y = g.height - (ev.y - oy) / s - g.oy
        i, j = g.to_index(x, y)
        if 0 <= i <= g.ny - 1 and 0 <= j <= g.nx - 1:
            z = g.z[int(round(i)), int(round(j))]
            if self.settings["zzero"] == "bottom":
                z += g.depth + self.settings["base"]
            self.coord.set_text("X %.2f  Y %.2f  Z %.2f" % (x, y, z))
        else:
            self.coord.set_text("")

    # ---------- Berechnung ----------
    def op_key(self, kind):
        keys = sorted(k for k in self.settings if k.startswith(kind[0] + "_"))
        return (self.grid_version,) + tuple(self.settings[k] for k in keys) + \
            tuple(self.settings[k] for k in ("clearance", "tol", "base", "depth"))

    def needed_ops(self, kinds):
        s = self.settings
        need = []
        for k in kinds:
            if not s[k[0] + "_enable"]:
                continue
            if k in self.paths and self.paths[k][0] == self.op_key(k):
                continue
            need.append(k)
        return need

    def run_job(self, kinds, after=None):
        """Berechnet fehlende Bahnen im Hintergrund, dann after()."""
        need = self.needed_ops(kinds)
        if not need:
            if after:
                after()
            return
        grid = self.grid
        s = dict(self.settings)
        m = {k: s[k] for k in MACHINE_KEYS}
        keys = {k: self.op_key(k) for k in need}
        self.busy = True
        self.cancel = False
        self.b_cancel.set_sensitive(True)
        self.update_sensitivity()

        def progress(f, text):
            if self.cancel:
                raise Cancelled()
            GLib.idle_add(self.set_progress, f, text)

        def work():
            res, err = {}, None
            try:
                for n, k in enumerate(need):
                    sub = (lambda f, t, n=n: progress((n + f) / len(need), t))
                    if k == "rough":
                        polys = roughing_paths(grid, s, m, sub)
                        op = dict(name="Schruppen", tool_no=s["r_toolno"],
                                  tool=tool_desc(s["r_tool"], s["r_dia"]),
                                  rpm=s["r_rpm"], feed=s["r_feed"], plunge=s["r_plunge"],
                                  polys=polys)
                    elif k == "contour":
                        polys = contour_paths(grid, s, m, sub)
                        op = dict(name="Kontur", tool_no=s["c_toolno"],
                                  tool=tool_desc("flat", s["c_dia"]),
                                  rpm=s["c_rpm"], feed=s["c_feed"], plunge=s["c_plunge"],
                                  polys=polys, warn=contour_warnings(grid, s))
                    else:
                        polys = finishing_paths(grid, s, m, sub)
                        op = dict(name="Schlichten", tool_no=s["f_toolno"],
                                  tool=tool_desc(s["f_tool"], s["f_dia"], s["f_angle"]),
                                  rpm=s["f_rpm"], feed=s["f_feed"], plunge=s["f_plunge"],
                                  polys=polys)
                    op["minutes"] = estimate_minutes(op, m, m["safe_z"])
                    res[k] = (keys[k], op)
            except Cancelled:
                err = "Abgebrochen."
            except Exception as e:
                import traceback
                traceback.print_exc()
                err = "Fehler bei der Berechnung: %s" % e
            GLib.idle_add(done, res, err)

        def done(res, err):
            self.busy = False
            self.b_cancel.set_sensitive(False)
            self.progress.set_fraction(0)
            self.progress.set_text("")
            if grid is self.grid:
                self.paths.update(res)
            self.update_sensitivity()
            self.area.queue_draw()
            if err:
                self.set_status(err)
            elif grid is not self.grid:
                self.set_status("Relief wurde während der Berechnung geändert – bitte neu berechnen.")
            else:
                self.show_path_stats()
                if after and grid is self.grid:
                    after()
            return False

        threading.Thread(target=work, daemon=True).start()

    def set_progress(self, f, text):
        self.progress.set_fraction(max(0.0, min(1.0, f)))
        self.set_status(text)
        return False

    def show_path_stats(self):
        parts = []
        for k in ("rough", "finish", "contour"):
            if k in self.paths:
                op = self.paths[k][1]
                npts = sum(len(p.pts) for p in op["polys"])
                parts.append("%s: %d Züge, %d Punkte, ca. %d min"
                             % (op["name"], len(op["polys"]), npts, round(op["minutes"])))
                parts += ["⚠ " + w for w in op.get("warn", [])]
        if parts:
            self.set_status("  |  ".join(parts))

    def on_calc(self, _b):
        if self.grid is None or self.busy:
            return
        s = self.settings
        if not s["r_enable"] and not s["f_enable"] and not s["c_enable"]:
            self.set_status("Keine Bearbeitung aktiv (Schruppen, Schlichten, Kontur).")
            return
        self.run_job(["rough", "finish", "contour"], self.show_path_stats)

    def on_cancel(self, _b):
        self.cancel = True

    # ---------- Export ----------
    def stl_dialog(self):
        """Exportoptionen für STL mit Live-Anzeige von Auflösung, Dreiecken und
        Dateigröße. Liefert True bei „Weiter“."""
        s = self.settings
        g = self.grid
        dlg = Gtk.Dialog(title="STL exportieren", transient_for=self, modal=True)
        dlg.add_buttons("_Abbrechen", Gtk.ResponseType.CANCEL, "_Speichern …", Gtk.ResponseType.OK)
        dlg.set_default_response(Gtk.ResponseType.OK)
        grid = Gtk.Grid(column_spacing=12, row_spacing=8, margin=14)
        dlg.get_content_area().add(grid)
        spin = Gtk.SpinButton.new_with_range(1, 50, 1)
        spin.set_value(s["stl_step"])
        sw = Gtk.Switch()
        sw.set_active(s["stl_ascii"])
        sw.set_halign(Gtk.Align.START)
        info = {k: Gtk.Label(xalign=0) for k in ("size", "res", "tris", "file")}
        rows = [("Ausdünnung (jeder n-te Rasterpunkt)", spin),
                ("Als Text (ASCII) speichern", sw),
                ("Werkstück", info["size"]),
                ("Effektive Auflösung", info["res"]),
                ("Dreiecke", info["tris"]),
                ("Dateigröße (ca.)", info["file"])]
        for r, (lbl, w) in enumerate(rows):
            grid.attach(Gtk.Label(label=lbl, xalign=0), 0, r, 1, 1)
            grid.attach(w, 1, r, 1, 1)
        hint = Gtk.Label(xalign=0)
        hint.set_line_wrap(True)
        hint.set_max_width_chars(48)
        hint.set_markup("<small>Ausdünnung 2 halbiert die Auflösung und ergibt etwa ein Viertel "
                        "der Dreiecke. Die Außenkontur bleibt dabei glatt. ASCII-Dateien sind "
                        "etwa 4,6-mal größer, werden aber von fast jedem Programm gelesen.</small>")
        grid.attach(hint, 0, len(rows), 2, 1)
        cache = {}

        def update(*_):
            step = int(spin.get_value())
            if step not in cache:
                cache[step] = stl_triangle_count(g, step)
            n = cache[step]
            size = (84 + 50 * n) if not sw.get_active() else 230 * n
            info["size"].set_text("%.1f × %.1f × %.1f mm" % (g.width, g.height,
                                                          s["depth"] + s["base"]))
            info["res"].set_text("%s mm" % fmt(round(max(g.rx, g.ry) * step, 3)))
            info["tris"].set_text("{:,}".format(n).replace(",", "."))
            info["file"].set_text("%.1f MB" % (size / 1e6))

        spin.connect("value-changed", update)
        sw.connect("notify::active", update)
        update()
        dlg.show_all()
        ok = dlg.run() == Gtk.ResponseType.OK
        if ok:
            s["stl_step"] = int(spin.get_value())
            s["stl_ascii"] = sw.get_active()
        dlg.destroy()
        return ok

    def ask_save(self, title, name, pattern):
        dlg = Gtk.FileChooserDialog(title=title, parent=self,
                                    action=Gtk.FileChooserAction.SAVE)
        dlg.add_buttons("_Abbrechen", Gtk.ResponseType.CANCEL,
                        "_Speichern", Gtk.ResponseType.ACCEPT)
        dlg.set_do_overwrite_confirmation(True)
        dlg.set_current_name(name)
        if self.src_path:
            dlg.set_current_folder(os.path.dirname(os.path.abspath(self.src_path)))
        flt = Gtk.FileFilter()
        flt.set_name(pattern)
        flt.add_pattern(pattern)
        dlg.add_filter(flt)
        path = dlg.get_filename() if dlg.run() == Gtk.ResponseType.ACCEPT else None
        dlg.destroy()
        return path

    def on_export(self, _mi, kind):
        if self.grid is None or self.busy:
            return
        base = os.path.splitext(os.path.basename(self.src_path or "relief"))[0]
        s = self.settings
        if kind == "stl":
            if not self.stl_dialog():
                return
            path = self.ask_save("STL speichern", base + "_relief.stl", "*.stl")
            if path:
                try:
                    n = write_stl(path, self.grid, s["base"], s["stl_step"], s["stl_ascii"])
                    self.set_status("STL gespeichert: %s (%d Dreiecke, %.1f MB)"
                                    % (path, n, os.path.getsize(path) / 1e6))
                except Exception as e:
                    self.error("STL konnte nicht gespeichert werden:\n%s" % e)
            return
        kinds = {"rough": ["rough"], "finish": ["finish"], "contour": ["contour"],
                 "both": ["rough", "finish", "contour"]}[kind]
        kinds = [k for k in kinds if s[k[0] + "_enable"]]
        if not kinds:
            self.error("Die gewählte Bearbeitung ist deaktiviert.")
            return
        nums = [s[k[0] + "_toolno"] for k in kinds]
        if len(set(nums)) < len(nums):
            self.set_status("Hinweis: Mehrere Bearbeitungen verwenden dieselbe Werkzeugnummer.")
        suffix = {"rough": "_schruppen", "finish": "_schlichten", "contour": "_kontur",
                  "both": "_komplett"}[kind]
        path = self.ask_save("G-Code speichern", base + suffix + ".ngc", "*.ngc")
        if not path:
            return

        def write():
            ops = [self.paths[k][1] for k in kinds if k in self.paths]
            try:
                m = {k: s[k] for k in MACHINE_KEYS}
                t = write_gcode(path, ops, s, m, self.grid, self.src_path)
                self.set_status("G-Code gespeichert: %s (geschätzt ca. %d min)" % (path, round(t)))
            except Exception as e:
                self.error("G-Code konnte nicht gespeichert werden:\n%s" % e)

        self.run_job(kinds, write)

    # ---------- Diverses ----------
    def set_status(self, text):
        self.status.set_text(text)
        self.status.set_tooltip_text(text.replace("  |  ", "\n"))
        return False

    def error(self, text):
        d = Gtk.MessageDialog(transient_for=self, modal=True,
                              message_type=Gtk.MessageType.ERROR,
                              buttons=Gtk.ButtonsType.OK, text=text)
        d.run()
        d.destroy()

    @staticmethod
    def clean_settings(data):
        """Nur bekannte Schlüssel mit passendem Typ übernehmen (ältere Dateien)."""
        d = defaults()
        out = {}
        for k, v in data.items():
            if k not in d:
                continue
            if type(v) is type(d[k]):
                out[k] = v
            elif isinstance(d[k], float) and isinstance(v, int) and not isinstance(v, bool):
                out[k] = float(v)
        return out

    def load_config(self):
        try:
            with open(CONFIG_FILE, encoding="utf-8") as f:
                return self.clean_settings(json.load(f))
        except Exception:
            return {}

    # ---------- Projekte ----------
    def project_filter(self, dlg):
        flt = Gtk.FileFilter()
        flt.set_name("ReliefCNC-Projekt (*.rcnc)")
        flt.add_pattern("*.rcnc")
        dlg.add_filter(flt)

    def on_project_new(self, *_):
        """Reiter „Relief“ auf Standard zurücksetzen; Werkzeug-, Bearbeitungs- und
        Maschinendaten (alle anderen Reiter) bleiben erhalten."""
        st = dict(self.settings)
        d = defaults()
        for it in PAGES[0][1]:
            if it[0] != "_h" and it[0] in d:
                st[it[0]] = d[it[0]]
        for k in self.widgets:
            if k in st:
                self.set_widget(k, st[k])
        self.settings.update(st)
        self.gray = self.alpha = self.grid = self.color = None
        self.src_path = self.project_path = None
        self.grid_version += 1
        self.paths.clear()
        self.pix_cache = {}
        self.r3d_cache = (None, None)
        self.cam = dict(az=-25.0, el=40.0, zoom=1.0, pan=[0.0, 0.0])
        self.update_title()
        self.update_sensitivity()
        self.area.queue_draw()
        self.set_status("Neues Projekt – bitte ein Bild öffnen.")

    def on_project_open(self, *_):
        dlg = Gtk.FileChooserDialog(title="Projekt öffnen", parent=self,
                                    action=Gtk.FileChooserAction.OPEN)
        dlg.add_buttons("_Abbrechen", Gtk.ResponseType.CANCEL, "_Öffnen", Gtk.ResponseType.ACCEPT)
        self.project_filter(dlg)
        if self.project_path:
            dlg.set_current_folder(os.path.dirname(self.project_path))
        path = dlg.get_filename() if dlg.run() == Gtk.ResponseType.ACCEPT else None
        dlg.destroy()
        if path:
            self.load_project(path)

    def on_project_save(self, *_):
        if self.project_path:
            self.save_project(self.project_path)
        else:
            self.on_project_save_as()

    def on_project_save_as(self, *_):
        base = os.path.splitext(os.path.basename(self.project_path or self.src_path or "relief"))[0]
        dlg = Gtk.FileChooserDialog(title="Projekt speichern", parent=self,
                                    action=Gtk.FileChooserAction.SAVE)
        dlg.add_buttons("_Abbrechen", Gtk.ResponseType.CANCEL, "_Speichern", Gtk.ResponseType.ACCEPT)
        dlg.set_do_overwrite_confirmation(True)
        dlg.set_current_name(base + ".rcnc")
        folder = self.project_path or self.src_path
        if folder:
            dlg.set_current_folder(os.path.dirname(os.path.abspath(folder)))
        self.project_filter(dlg)
        path = dlg.get_filename() if dlg.run() == Gtk.ResponseType.ACCEPT else None
        dlg.destroy()
        if path:
            if not path.lower().endswith(".rcnc"):
                path += ".rcnc"
            self.save_project(path)

    @staticmethod
    def _rel(path, start):
        try:
            return os.path.relpath(path, start)
        except ValueError:                    # anderes Laufwerk (Windows)
            return None

    def save_project(self, path):
        pdir = os.path.dirname(os.path.abspath(path))
        st = dict(self.settings)
        data = {
            "app": APP_NAME, "version": 1,
            "image": os.path.abspath(self.src_path) if self.src_path else None,
            "image_rel": self._rel(os.path.abspath(self.src_path), pdir) if self.src_path else None,
            "dxf_rel": self._rel(os.path.abspath(st["dxf_file"]), pdir) if st.get("dxf_file") else None,
            "camera": self.cam,
            "settings": st,
        }
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1, ensure_ascii=False)
        except Exception as e:
            self.error("Projekt konnte nicht gespeichert werden:\n%s" % e)
            return
        self.project_path = path
        self.update_title()
        self.set_status("Projekt gespeichert: %s" % path)

    def load_project(self, path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("app") != APP_NAME:
                raise ValueError("keine ReliefCNC-Projektdatei")
        except Exception as e:
            self.error("Projekt konnte nicht geöffnet werden:\n%s" % e)
            return
        pdir = os.path.dirname(os.path.abspath(path))

        def resolve(rel, absolute):
            for p in ((os.path.join(pdir, rel) if rel else None), absolute):
                if p and os.path.isfile(p):
                    return os.path.normpath(p)
            return None

        st = defaults()
        st.update(self.clean_settings(data.get("settings", {})))
        missing = []
        if st.get("dxf_file"):
            dxf = resolve(data.get("dxf_rel"), st["dxf_file"])
            if dxf:
                st["dxf_file"] = dxf
            else:
                missing.append("DXF: " + st["dxf_file"])
        for k in self.widgets:
            if k in st:
                self.set_widget(k, st[k])
        self.settings.update(st)
        cam = data.get("camera")
        if isinstance(cam, dict) and {"az", "el", "zoom", "pan"} <= set(cam):
            self.cam = dict(cam, pan=list(cam["pan"]))
        self.project_path = path
        self.paths.clear()
        img = resolve(data.get("image_rel"), data.get("image"))
        if img:
            self.open_image(img, keep_size=True)
        elif data.get("image"):
            missing.append("Bild: " + data["image"])
        self.update_sensitivity()
        self.update_title()
        self.area.queue_draw()
        if missing:
            self.error("Projekt geöffnet, aber nicht gefunden:\n" + "\n".join(missing))
        else:
            self.set_status("Projekt geöffnet: %s" % path)

    def update_title(self):
        parts = []
        if self.project_path:
            parts.append(os.path.basename(self.project_path))
        if self.src_path:
            parts.append(os.path.basename(self.src_path))
        self.get_titlebar().set_subtitle(" – ".join(parts))

    def on_quit(self, *_):
        try:
            os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self.settings, f, indent=1)
        except Exception:
            pass
        Gtk.main_quit()
        return False


def main():
    initial = sys.argv[1] if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]) else None
    ReliefApp(initial)
    Gtk.main()


if __name__ == "__main__":
    main()
