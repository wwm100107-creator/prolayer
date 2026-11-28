"""Finds cast shadows around objects and lifts them into multiply layers.

There is no trained detector here. A shadow is modelled as what it physically
is: pixels next to an object that are darker than the lit surface around them
but keep that surface's hue. That is reliable on plain and softly textured
surfaces, and can miss or misread shadows on busy ones.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .pipeline import Layer, _bbox, _dilate, _smooth_fill

WORK_SIDE = 1024
MIN_DARKNESS = 0.08
MIN_MEAN_DARKNESS = 0.12
MAX_CHROMA_SHIFT = 16.0
MAX_ALPHA = 0.85
# A dark area covering this much of the search limit is scenery, not a shadow.
MAX_OUTER_CONTACT = 0.3
ALPHA_EPS = 0.02
SOFT_EDGE_RATIO = 0.2
HARD_EDGE_PERCENTILE = 80
MIN_SAME_HUE = 0.9
MAX_SURFACE_DETAIL = 6.0
PAGE_SHADOW_MIN_PIXELS = 64
# Lightness change per pixel that counts as an edge, how far around a shadow to
# look, and how much of that surround may be edge.
PAGE_EDGE_STEP = 3.0
PAGE_EVEN = 2.0
PAGE_SHADOW_RING = 4
PAGE_SHADOW_EDGED = 0.6
# Shadows on the shapes of a design: a shape is plain when this share of it is
# within this Lab distance of its commonest colour. A shadow on it is at least
# this dark somewhere, and is carried this many pixels past where it can be read.
SURFACE_MIN_PIXELS = 400
SURFACE_EVEN = 0.6
SURFACE_EVEN_DISTANCE = 6.0
SURFACE_MIN_DARKNESS = 0.03
SURFACE_PEAK_DARKNESS = 0.08
SURFACE_SHADOW_REACH = 6
# How far from a shadow its caster may stop, and how fast a shadow fades away from it.
CASTER_REACH = 8
CASTER_FALLOFF = 12.0


def _gradient(lightness: np.ndarray) -> np.ndarray:
    """Brightness change per pixel."""
    grad_x = cv2.Sobel(lightness, cv2.CV_32F, 1, 0, ksize=3) / 8
    grad_y = cv2.Sobel(lightness, cv2.CV_32F, 0, 1, ksize=3) / 8
    return np.hypot(grad_x, grad_y)


def _masked_blur(image: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that ignores invalid pixels, so objects cannot bleed in."""
    weight = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    blurred = cv2.GaussianBlur(image.astype(np.float32) * valid[..., None], (0, 0), sigma)
    return blurred / np.maximum(weight[..., None], 1e-3)


def estimate(rgb: np.ndarray, objects: np.ndarray) -> np.ndarray:
    """Shadow opacity in [0, 1] at full resolution; zero on the objects."""
    height, width = rgb.shape[:2]
    none = np.zeros((height, width), np.float32)
    scale = min(1.0, WORK_SIDE / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    body = cv2.resize(objects.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.3
    if not body.any():
        return none

    # Sized by the largest single object: the union of many would search everywhere.
    count, _, stats, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    reach = int(np.clip(math.sqrt(stats[1:, cv2.CC_STAT_AREA].max()) * 0.3, 8, 240))
    near = _dilate(body, reach)
    far = ~near
    if far.mean() < 0.05:  # nothing left to tell what the lit surface looks like
        return none

    # On wood grain or foliage, surface variation looks exactly like shadow.
    detail = np.abs(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), cv2.CV_32F))
    if float(detail[far].mean()) > MAX_SURFACE_DETAIL:
        return none

    sigma = max(1.5, reach / 10)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    observed = _masked_blur(lab, ~_dilate(body, 1), sigma)
    lit = _smooth_fill(np.clip(_masked_blur(lab, far, sigma), 0, 255).astype(np.uint8), far).astype(np.float32)

    darkness = np.clip(1 - (observed[..., 0] + 1) / (lit[..., 0] + 1), 0, 1).astype(np.float32)
    chroma = np.hypot(observed[..., 1] - lit[..., 1], observed[..., 2] - lit[..., 2])
    zone = near & ~_dilate(body, 1)
    candidate = zone & (darkness >= MIN_DARKNESS) & (chroma <= MAX_CHROMA_SHIFT)

    contact = _dilate(body, 2 + int(sigma))
    outer = near & ~_dilate(body, max(2, reach - 2))
    outer_total = max(int(outer.sum()), 1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    min_area = max(30, int(body.sum() * 0.01))
    gradient = _gradient(lab[..., 0].astype(np.float32))
    band = 3 + int(sigma)
    clear_of_objects = ~_dilate(body, 3)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < min_area:
            continue
        part = labels == label
        if not (part & contact).any() or darkness[part].mean() < MIN_MEAN_DARKNESS:
            continue
        if (part & outer).sum() / outer_total > MAX_OUTER_CONTACT:
            continue
        # A drawn shape next to the object has a crisp outline; a cast shadow fades.
        rim = _dilate(part, band) & _dilate(~part, band) & clear_of_objects
        step = float(np.percentile((lit[..., 0] - observed[..., 0])[part], 75))
        keep[label] = not rim.any() or float(np.percentile(gradient[rim], HARD_EDGE_PERCENTILE)) < step * SOFT_EDGE_RATIO
    if not keep.any():
        return none

    soft = cv2.GaussianBlur(keep[labels].astype(np.float32), (0, 0), max(1.0, sigma / 2))
    alpha = np.clip(darkness * soft, 0, MAX_ALPHA).astype(np.float32)
    full = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR) if scale < 1 else alpha
    full[objects] = 0
    full[full < ALPHA_EPS] = 0
    return full


def without_shadow_masks(rgb: np.ndarray, masks: list[np.ndarray]) -> list[np.ndarray]:
    """Drops masks that are really shadows: SAM outlines them like any object.

    A shadow is darker than the surface beside it, keeps that surface's hue,
    has a soft outline where it meets that surface, and touches another object.
    """
    height, width = rgb.shape[:2]
    scale = min(1.0, WORK_SIDE / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    lab = cv2.cvtColor(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)
    gradient = _gradient(lab[..., 0])
    small = [cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 for m in masks]
    union_count = np.sum(small, axis=0)

    kept = []
    for mask, small_mask in zip(masks, small):
        others = (union_count - small_mask.astype(np.int32)) > 0
        keep = True
        area = int(small_mask.sum())
        if area and (_dilate(small_mask, 3) & others).any():
            reach = max(4, int(math.sqrt(area) * 0.15))
            ring = _dilate(small_mask, reach) & ~_dilate(small_mask, 2) & ~_dilate(others, 2)
            # Both sides of the outline: SAM's edge can sit a few pixels off the real one.
            outline = _dilate(small_mask, 3) & _dilate(~small_mask, 3) & ~_dilate(others, 4)
            if ring.sum() >= 20 and outline.sum() >= 10:
                inside, around = lab[small_mask].mean(axis=0), lab[ring].mean(axis=0)
                drop = float(around[0] - inside[0])
                # Per pixel: a mean hides a figure whose colours happen to average grey.
                same_hue = np.hypot(*np.moveaxis(lab[small_mask][:, 1:] - around[1:], 1, 0)) <= MAX_CHROMA_SHIFT
                if drop >= around[0] * MIN_MEAN_DARKNESS and float(same_hue.mean()) >= MIN_SAME_HUE:
                    # Hard edges cross the whole brightness step in about two pixels.
                    keep = float(np.percentile(gradient[outline], HARD_EDGE_PERCENTILE)) >= drop * SOFT_EDGE_RATIO
        if keep:
            kept.append(mask)
    return kept


def on_page(rgb: np.ndarray, page: np.ndarray, taken: np.ndarray) -> np.ndarray:
    """Shadow opacity on the plain page of a design, read off the page's own colour.

    The page's colour is known there, so no lit surface has to be guessed. A
    soft shadow keeps the page's hue, is darker, and fades into the page. A
    pale shape drawn on the page is darker too, but it ends at an edge all the
    way round. `taken` is what objects already cover.
    """
    height, width = rgb.shape[:2]
    none = np.zeros((height, width), np.float32)
    if not page.any():
        return none
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    low, lit, high = np.percentile(lab[page], (25, 50, 75), axis=0)
    # On a page that shades from one colour to another, darker says nothing.
    if float((high - low).max()) > PAGE_EVEN:
        return none
    # A shadow layer multiplies colour, so its strength is read from colour, not lightness.
    paper = np.median(rgb[page], axis=0).astype(np.float32)
    darkness = np.clip(1 - (rgb.astype(np.float32).sum(axis=2) + 1) / (float(paper.sum()) + 1), 0, 1)
    chroma = np.hypot(lab[..., 1] - lit[1], lab[..., 2] - lit[2])
    crisp = _dilate(_gradient(lab[..., 0]) >= PAGE_EDGE_STEP, 2)
    # Cut along every edge, a shadow comes apart from the things it touches.
    like = ~taken & ~crisp & (darkness >= ALPHA_EPS) & (darkness <= MAX_ALPHA) & (chroma <= MAX_CHROMA_SHIFT)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(like.astype(np.uint8), connectivity=8)
    solid = taken | crisp
    keep = np.zeros(count, bool)
    reach = PAGE_SHADOW_RING
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < PAGE_SHADOW_MIN_PIXELS:
            continue
        x, y, w, h = (stats[label, key] for key in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        x0, y0, x1, y1 = max(0, x - reach), max(0, y - reach), min(width, x + w + reach), min(height, y + h + reach)
        part = labels[y0:y1, x0:x1] == label
        around = _dilate(part, reach) & ~part
        # Something has to cast it, yet most of its outline has to fade away.
        if not (around & solid[y0:y1, x0:x1]).any():
            continue
        ring = around & ~taken[y0:y1, x0:x1]
        keep[label] = ring.sum() >= 8 and float(crisp[y0:y1, x0:x1][ring].mean()) <= PAGE_SHADOW_EDGED
    return np.where(keep[labels], darkness, 0).astype(np.float32)


def _caster(owner: np.ndarray, shade: np.ndarray, darkness: np.ndarray, candidates: np.ndarray) -> int:
    """Which of the layers beside a shadow casts it.

    A shadow is darkest close to what casts it. Something that merely pokes
    into it, like a stripe ending on the shadowed card, has only a little of
    the shadow near it.
    """
    if len(candidates) == 1:
        return int(candidates[0])
    weight = darkness[shade]
    best, best_score = int(candidates[0]), -1.0
    for candidate in candidates:
        distance = cv2.distanceTransform((owner != candidate).astype(np.uint8), cv2.DIST_L2, 5)[shade]
        score = float((weight * np.exp(-distance / CASTER_FALLOFF)).sum())
        if score > best_score:
            best, best_score = int(candidate), score
    return best


def on_surfaces(
    rgb: np.ndarray, masks: list[np.ndarray], skip: set[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Shadows that layers cast onto the plain shapes below them, in a design.

    `masks` are the visible parts of the layers, bottom to top. A card's own
    colour is known from the rest of the card, so a shadow on it is read the
    same way as on the page: darker, same hue, fading into the card, and
    touching a layer above it, which casts it. Returns (opacity, index of the
    layer casting it, or -1). Layers in `skip` are never taken as surfaces.
    """
    height, width = rgb.shape[:2]
    alpha = np.zeros((height, width), np.float32)
    caster = np.full((height, width), -1, np.int32)
    if len(masks) < 2:
        return alpha, caster
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    crisp = _dilate(_gradient(lab[..., 0]) >= PAGE_EDGE_STEP, 2)
    owner = np.full((height, width), -1, np.int32)
    for z, mask in enumerate(masks):
        owner[mask] = z
    colour_sum = rgb.astype(np.float32).sum(axis=2)
    for b, surface in enumerate(masks):
        if b in skip or surface.sum() < SURFACE_MIN_PIXELS:
            continue
        box = _bbox(_dilate(surface, SURFACE_SHADOW_REACH))
        x0, y0, x1, y1 = box
        part = surface[y0:y1, x0:x1]
        above = owner[y0:y1, x0:x1] > b
        if not (_dilate(part, 2) & above).any():
            continue
        # The card's own colour: the most common one on it.
        pixels = rgb[y0:y1, x0:x1][part]
        codes = (pixels // 4).astype(np.int32) @ np.array([4096, 64, 1], np.int32)
        common = codes == np.bincount(codes).argmax()
        lit = np.median(pixels[common], axis=0).astype(np.float32)
        lit_lab = cv2.cvtColor(lit.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(3).astype(np.float32)
        crop_lab = lab[y0:y1, x0:x1]
        near_lit = np.linalg.norm(crop_lab[part] - lit_lab, axis=1) <= SURFACE_EVEN_DISTANCE
        if float(near_lit.mean()) < SURFACE_EVEN:
            continue
        darkness = np.clip(1 - (colour_sum[y0:y1, x0:x1] + 1) / (float(lit.sum()) + 1), 0, 1)
        chroma = np.hypot(crop_lab[..., 1] - lit_lab[1], crop_lab[..., 2] - lit_lab[2])
        like = (
            part
            & ~crisp[y0:y1, x0:x1]
            & (darkness >= SURFACE_MIN_DARKNESS)
            & (darkness <= MAX_ALPHA)
            & (chroma <= MAX_CHROMA_SHIFT)
        )
        count, labels, stats, _ = cv2.connectedComponentsWithStats(like.astype(np.uint8), connectivity=8)
        found = np.zeros(part.shape, bool)
        local_caster = np.full(part.shape, -1, np.int32)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < PAGE_SHADOW_MIN_PIXELS:
                continue
            shade = labels == label
            if float(darkness[shade].max()) < SURFACE_PEAK_DARKNESS:
                continue
            # The caster's edge is crisp, so the readable shadow starts a few pixels off it.
            touching = np.unique(owner[y0:y1, x0:x1][_dilate(shade, CASTER_REACH) & above])
            if not len(touching):
                continue
            # Most of its outline on the card has to fade away; along the caster it cannot.
            around = _dilate(shade, PAGE_SHADOW_RING) & ~shade
            ring = around & part & ~_dilate(above, CASTER_REACH)
            if ring.sum() < 8 or float(crisp[y0:y1, x0:x1][ring].mean()) > PAGE_SHADOW_EDGED:
                continue
            found |= shade
            local_caster[shade] = _caster(owner[y0:y1, x0:x1], shade, darkness, touching)
        if not found.any():
            continue
        # The last pixels before the caster's edge mix with its colour. The shadow
        # carries on across them and under the caster, so no light rim is left.
        band = _dilate(found, SURFACE_SHADOW_REACH) & ~found & (part | above)
        known = found | (part & ~band)
        levels = np.where(found, darkness, 0)
        levels = np.repeat(np.clip(levels * 255 + 0.5, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        carried = _smooth_fill(levels, known)[..., 0] / 255.0
        opacity = np.where(found, darkness, np.where(band, carried, 0)).astype(np.float32)
        _, nearest = cv2.distanceTransformWithLabels(
            (~found).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        by_label = np.full(int(nearest.max()) + 1, -1, np.int32)
        by_label[nearest[found]] = local_caster[found]
        cast_by = np.where(opacity > ALPHA_EPS, by_label[nearest], -1)
        region = (opacity > ALPHA_EPS) & (cast_by >= 0)
        view_alpha, view_caster = alpha[y0:y1, x0:x1], caster[y0:y1, x0:x1]
        stronger = region & (opacity > view_alpha)
        view_alpha[stronger] = opacity[stronger]
        view_caster[stronger] = cast_by[stronger]
    return alpha, caster


def relight(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Removes a shadow by undoing its darkening, which keeps surface texture."""
    return np.clip(rgb.astype(np.float32) / (1 - alpha[..., None]) + 0.5, 0, 255).astype(np.uint8)


def make_layer(alpha: np.ndarray, name: str) -> Layer | None:
    box = _bbox(alpha > ALPHA_EPS)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    crop = alpha[y0:y1, x0:x1]
    rgba = np.zeros((*crop.shape, 4), np.uint8)
    rgba[..., 3] = np.clip(crop * 255 + 0.5, 0, 255).astype(np.uint8)
    return Layer(rgba, x0, y0, name, blend_mode="multiply", kind="shadow")
