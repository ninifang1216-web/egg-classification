# -*- coding: utf-8 -*-
"""
egg_vision.py -- Core library: feature extraction from egg images
====================================================
Shared by scripts 02 / 04. The content corresponds exactly to the four
features in the presentation's "Feature Extraction" section:

  1. si          Shape Index = width / length x 100%
                 (normal 72~76%, elongated SI<72%, round SI>76%)
  2. circularity = 4*pi*area / perimeter^2  (how smooth the contour is)
  3. solidity    = contour area / convex-hull area  (detects bumps or unusual dents)
  4. symmetry    left-right symmetry = min(left, right) / max(left, right), 1.0 = perfectly symmetric

Pipeline: background removal with rembg(U2-Net) [default, more robust on complex
backgrounds] or Otsu -> morphological cleanup -> largest contour -> min-area rect /
convex hull / inertia-axis alignment -> four features
"""
import math

import cv2
import numpy as np


# ----------------------------------------------------------------------
# Image reading: use np.fromfile + imdecode so Windows paths containing
# non-ASCII characters can still be read
# ----------------------------------------------------------------------
def safe_imread(path, flags=cv2.IMREAD_COLOR):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, flags)
        return img
    except Exception:
        return None


# ----------------------------------------------------------------------
# Preprocessing: remove the background to obtain the "egg" foreground mask
# ----------------------------------------------------------------------
def preprocess(img):
    """Return (foreground mask fg, grayscale gray).

    Otsu can only split an image into black/white, but we do not know which
    side is the egg. Heuristic: the background always touches the image border
    while the egg is always in the center, so the side with the higher
    foreground ratio along the border is the background; the other side is
    the egg.
    """
    # Handle grayscale (1 channel) and transparent (BGRA) images
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    def border_frac(m):
        border = np.concatenate([m[0, :], m[-1, :], m[:, 0], m[:, -1]])
        return border.mean() / 255.0

    fg = (255 - th) if border_frac(th) > border_frac(255 - th) else th

    # Closing fills small gaps, opening removes small noise
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)

    # Fill holes: flood-fill from the corner; anything unreachable and not
    # foreground is a hole
    h, w = fg.shape
    if fg[0, 0] == 0:
        ff = fg.copy()
        ffmask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(ff, ffmask, (0, 0), 255)
        fg = fg | cv2.bitwise_not(ff)
    return fg, gray


# ----------------------------------------------------------------------
# Background removal with rembg (U2-Net): far more robust than Otsu on complex
# backgrounds (straw / cloth / hands). The model is loaded lazily and the whole
# batch shares one session (loaded only once).
# ----------------------------------------------------------------------
_REMBG_SESSION = None


def _get_rembg_session(model="u2net"):
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        from rembg import new_session
        _REMBG_SESSION = new_session(model)
    return _REMBG_SESSION


def rembg_mask(img, model="u2net"):
    """Return a binary foreground mask (0/255) using rembg(U2-Net). img is BGR."""
    from rembg import remove
    from PIL import Image
    session = _get_rembg_session(model)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out = np.array(remove(Image.fromarray(rgb), session=session))  # RGBA
    alpha = out[:, :, 3]
    mask = np.where(alpha > 127, 255, 0).astype(np.uint8)
    # Light closing to fill small holes
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


# ----------------------------------------------------------------------
# Left-right symmetry: first rotate the major axis to vertical, then compare
# the areas of the left and right halves
# ----------------------------------------------------------------------
def _left_right_symmetry(cnt, shape):
    pts = cnt.reshape(-1, 2).astype(np.float64)
    mean = pts.mean(axis=0)
    cov = np.cov((pts - mean).T)               # covariance matrix
    eigvals, eigvecs = np.linalg.eigh(cov)
    v = eigvecs[:, int(np.argmax(eigvals))]    # major-axis direction (largest eigenvalue)
    phi = math.atan2(v[1], v[0])
    rot = math.pi / 2 - phi                    # rotate the major axis to vertical
    c, s = math.cos(rot), math.sin(rot)
    dx, dy = pts[:, 0] - mean[0], pts[:, 1] - mean[1]
    rx = dx * c - dy * s
    ry = dx * s + dy * c

    M = 150                                    # margin so the rotation stays inside the canvas
    h, w = shape
    mask = np.zeros((h + 2 * M, w + 2 * M), np.uint8)
    poly = np.stack([rx + mean[0] + M, ry + mean[1] + M], axis=1).astype(np.int32)
    cv2.fillPoly(mask, [poly], 255)

    colsum = mask.sum(axis=0) / 255.0          # foreground pixel count per column
    cxi = int(round(rx.mean() + mean[0] + M))
    cxi = min(max(cxi, 1), len(colsum) - 1)
    left = colsum[:cxi].sum()
    right = colsum[cxi:].sum()
    if max(left, right) <= 0:
        return 0.0
    return min(left, right) / max(left, right)


# ----------------------------------------------------------------------
# Core function: input one image, return the four features + drawing info;
# return None on failure
# ----------------------------------------------------------------------
def extract_features(path, segment="rembg"):
    """segment: "rembg" = U2-Net background removal (default, robust on complex
    backgrounds); "otsu" = legacy Otsu."""
    img = safe_imread(path)
    if img is None:
        return None
    if segment == "rembg":
        try:
            fg = rembg_mask(img)
        except ImportError:
            fg, _ = preprocess(img)  # fall back to Otsu when rembg is unavailable
    else:
        fg, _ = preprocess(img)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < 500:                     # too small -> treat as noise
        return None

    # The binarized contour has pixel-level jaggedness that overestimates the
    # perimeter -> smooth it first with approxPolyDP
    # (eps=0.002*perimeter removes the jaggedness without erasing the bump
    # details of a deformed egg)
    per_raw = cv2.arcLength(cnt, True)
    cnt = cv2.approxPolyDP(cnt, 0.002 * per_raw, True)

    # Safety check: if the contour covers more than ~80% of the whole image,
    # background removal almost certainly failed (e.g. the egg lacks contrast
    # with the background). Flag it so the user can inspect it.
    img_area = img.shape[0] * img.shape[1]
    flag = "contour_too_large(background removal may have failed)" if area > 0.8 * img_area else ""

    per = cv2.arcLength(cnt, True)
    circularity = (4 * math.pi * area / (per * per)) if per > 0 else 0.0

    # Feature 1: Shape Index (short side / long side of the min-area rect)
    rect = cv2.minAreaRect(cnt)
    (_, _), (rw, rh), _angle = rect
    length = max(rw, rh)
    width = min(rw, rh)
    si = (width / length * 100.0) if length > 0 else 0.0

    # Feature 2: Solidity (contour area / convex-hull area)
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity = (area / hull_area) if hull_area > 0 else 0.0

    # Feature 3: left-right symmetry
    symmetry = _left_right_symmetry(cnt, fg.shape)

    return {
        "file": path,
        "area": float(area),
        "perimeter": float(per),
        "length": float(length),
        "width": float(width),
        "si": float(si),
        "circularity": float(circularity),
        "solidity": float(solidity),
        "symmetry": float(symmetry),
        "flag": flag,
        "contour": cnt,
        "box_points": cv2.boxPoints(rect),
    }


# ----------------------------------------------------------------------
# Draw a visual preview (green = contour, blue = min-area rect) so the
# segmentation result can be checked by eye
# ----------------------------------------------------------------------
def draw_preview(img, feats, label=""):
    vis = img.copy()
    cv2.drawContours(vis, [feats["contour"]], -1, (0, 255, 0), 2)
    box = feats["box_points"].astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [box], True, (255, 0, 0), 2)
    txt = "SI={:.1f} SOL={:.3f} SYM={:.3f}".format(
        feats["si"], feats["solidity"], feats["symmetry"])
    cv2.putText(vis, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 255), 2, cv2.LINE_AA)
    if label:
        cv2.putText(vis, label, (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return vis