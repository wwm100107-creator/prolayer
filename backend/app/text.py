"""Finds text, rebuilds each line as an editable layer, erases it from the picture."""
from __future__ import annotations

import difflib
import functools
import logging
import math
import os
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import engine
from .pipeline import Layer, _bbox, _dilate, _pad_box, _trim, inpaint_region

log = logging.getLogger("prolayer")

MIN_CONFIDENCE = 0.4
# Isolated words have nothing around them to misread, so even a shaky reading
# of a display face is worth offering: its pixels stay on screen until edited.
MIN_WORD_LETTERS = 2
STRETCH_TOLERANCE = 0.05
MIN_INK_OVERLAP = 0.55
MIN_LINE_HEIGHT = 10
MIN_CONTRAST = 40.0
MAX_TEXT_LAYERS = 60
FONT_DIR = Path(os.environ.get("PROLAYER_FONT_DIR", r"C:\Windows\Fonts"))
FIT_SIZE = 64
# A first reading below this confidence gets a second opinion from TrOCR.
READ_AGAIN = 0.75
MIN_WORD_OVERLAP = 0.35
# Checking tone marks: the height the line is compared at, how well the unmarked
# letters must fit it, how many pixels two spellings must differ by, and how
# much of that difference must favour the new one.
MARK_WORK_HEIGHT = 96
MARK_MIN_FIT = 0.45
MARK_MIN_DIFFERENCE = 6
MARK_MIN_GAIN = 0.35
# How far, relative to the line's height, a letter may sit from where the font puts it.
MARK_NUDGE = 0.03
# Letters that differ only by tone or hat: one reading, many spellings.
_TONES = (
    "aàáảãạăằắẳẵặâầấẩẫậ", "eèéẻẽẹêềếểễệ", "iìíỉĩị", "oòóỏõọôồốổỗộơờớởỡợ", "uùúủũụưừứửữự", "yỳýỷỹỵ", "dđ",
)
_FAMILY = {letter: family for family in _TONES for letter in family}
# Shapes one reader takes for another.
_LOOKALIKE = {"l": "I", "1": "I", "|": "I", "0": "O", "5": "S", "8": "B"}


class Font(NamedTuple):
    file: str
    family: str
    postscript: str
    weight: int


FONTS = [
    Font("arial.ttf", "Arial", "ArialMT", 400),
    Font("arialbd.ttf", "Arial", "Arial-BoldMT", 700),
    Font("times.ttf", "Times New Roman", "TimesNewRomanPSMT", 400),
    Font("timesbd.ttf", "Times New Roman", "TimesNewRomanPS-BoldMT", 700),
    Font("georgia.ttf", "Georgia", "Georgia", 400),
    Font("georgiab.ttf", "Georgia", "Georgia-Bold", 700),
    Font("verdana.ttf", "Verdana", "Verdana", 400),
    Font("verdanab.ttf", "Verdana", "Verdana-Bold", 700),
    Font("tahoma.ttf", "Tahoma", "Tahoma", 400),
    Font("tahomabd.ttf", "Tahoma", "Tahoma-Bold", 700),
    Font("segoeui.ttf", "Segoe UI", "SegoeUI", 400),
    Font("segoeuib.ttf", "Segoe UI", "SegoeUI-Bold", 700),
    Font("calibri.ttf", "Calibri", "Calibri", 400),
    Font("calibrib.ttf", "Calibri", "Calibri-Bold", 700),
    Font("impact.ttf", "Impact", "Impact", 400),
    Font("ariblk.ttf", "Arial Black", "Arial-Black", 900),
    Font("seguibl.ttf", "Segoe UI Black", "SegoeUI-Black", 900),
    Font("trebucbd.ttf", "Trebuchet MS", "TrebuchetMS-Bold", 700),
]


def _render_ink(font: ImageFont.FreeTypeFont, text: str) -> tuple[np.ndarray, int, int] | None:
    """Ink of `text` as drawn, plus where it sits relative to the baseline start.

    Measured from pixels because getbbox reports the origin, not the first
    glyph's ink, which would shift every line by its left bearing.
    """
    left, top, right, bottom = font.getbbox(text, anchor="ls")
    pad = 4
    origin = (pad - left, pad - top)
    canvas = Image.new("L", (right - left + 2 * pad, bottom - top + 2 * pad), 0)
    ImageDraw.Draw(canvas).text(origin, text, font=font, fill=255, anchor="ls")
    ink = np.array(canvas) > 127
    box = _bbox(ink)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    return ink[y0:y1, x0:x1], x0 - origin[0], y1 - origin[1]


def match_font(ink: np.ndarray, text: str) -> tuple[Font, float, float, float, float, float]:
    """Best installed font for this line of ink.

    Returns (font, size, x, y, overlap, horizontal scale) with x/y the baseline
    start in `ink` coordinates. Each candidate is sized to the width of the
    ink, then scored. A display face no installed font matches is sized to the
    ink's height and stretched to its width, so edited words fill the same space.
    """
    x0, y0, x1, y1 = _bbox(ink)
    width, height = x1 - x0, y1 - y0
    target = ink[y0:y1, x0:x1]
    best: tuple[float, Font, float, float, float, float] | None = None
    for candidate in FONTS:
        path = FONT_DIR / candidate.file
        if not path.exists():
            continue
        fitted = _render_ink(ImageFont.truetype(str(path), FIT_SIZE), text)
        if fitted is None:
            continue
        size = FIT_SIZE * width / fitted[0].shape[1]
        rendered = _render_ink(ImageFont.truetype(str(path), max(1, round(size))), text)
        if rendered is None:
            continue
        glyphs, bearing, descent = rendered
        resized = cv2.resize(glyphs.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        overlap = (resized & target).sum() / max((resized | target).sum(), 1)
        # Overlap alone favours wrong fonts stretched into the right box.
        score = overlap - 0.5 * abs(math.log(glyphs.shape[0] / height))
        if best is None or score > best[0]:
            best = (score, candidate, size, x0 - bearing, y1 - descent, float(overlap))
    if best is None:  # no known font on this machine: estimate from the ink
        return FONTS[0], height / 0.72, float(x0), float(y1), 1.0, 1.0
    _, font, size, x, y, overlap = best
    path = str(FONT_DIR / font.file)
    measured = _render_ink(ImageFont.truetype(path, max(1, round(size))), text)
    if measured is not None and abs(measured[0].shape[0] / height - 1) > STRETCH_TOLERANCE:
        size *= height / measured[0].shape[0]
        fitted = _render_ink(ImageFont.truetype(path, max(1, round(size))), text)
        if fitted is not None:
            glyphs, bearing, descent = fitted
            stretch = width / glyphs.shape[1]
            return font, size, x0 - bearing * stretch, y1 - descent, overlap, stretch
    return font, size, x, y, overlap, 1.0


def _fold(letter: str) -> str:
    """A letter without tone, case, or the difference between look-alikes."""
    letter = _LOOKALIKE.get(letter, letter).lower()
    family = _FAMILY.get(letter)
    return family[0] if family else letter


def _merge_readings(display: str, toned: str, toned_confidence: float) -> str:
    """One spelling from two readers.

    TrOCR reads heavy display type but knows no Vietnamese: it gives the
    letters and their case. EasyOCR knows the tones, so where both see the
    same letter, its tone goes onto TrOCR's letter.
    """
    if not display:
        return toned
    if not toned or toned_confidence >= READ_AGAIN:
        return toned or display
    folded_display, folded_toned = [_fold(c) for c in display], [_fold(c) for c in toned]
    out = []
    for tag, a0, a1, b0, b1 in difflib.SequenceMatcher(None, folded_display, folded_toned, autojunk=False).get_opcodes():
        ours, theirs = display[a0:a1], toned[b0:b1]
        if tag == "equal":
            for letter, other in zip(ours, theirs):
                has_tone = other.lower() in _FAMILY and other.lower() != _FAMILY[other.lower()][0]
                if has_tone and letter.lower() in _FAMILY:
                    letter = other.upper() if letter.isupper() else other.lower()
                out.append(letter)
        elif theirs and b1 == len(toned) and all(c in "?!.,:;" for c in theirs):
            # TrOCR turns a closing mark into a letter to finish an English word.
            out.append(theirs)
        else:
            out.append(ours)
    return "".join(out)


def _draw(face: ImageFont.FreeTypeFont, text: str, size: tuple[int, int], origin: tuple[int, int]) -> np.ndarray:
    canvas = Image.new("L", size, 0)
    ImageDraw.Draw(canvas).text(origin, text, font=face, fill=255, anchor="ls")
    return np.array(canvas) > 127


@functools.lru_cache(maxsize=4096)
def _has_glyph(file: str, letter: str) -> bool:
    """Whether a font draws this letter, rather than the box it draws for any it lacks."""
    face = ImageFont.truetype(str(FONT_DIR / file), FIT_SIZE)
    size, origin = (2 * FIT_SIZE, 2 * FIT_SIZE), (FIT_SIZE // 2, FIT_SIZE)
    return not np.array_equal(_draw(face, letter, size, origin), _draw(face, "\U0010fffd", size, origin))


def _mark_gain(added: np.ndarray, removed: np.ndarray, near_ink: np.ndarray) -> float:
    """Net pixels a change of spelling explains: marks gained on ink, or dropped off it."""
    return float(near_ink[added].sum() * 2 - added.sum() + removed.sum() - near_ink[removed].sum() * 2)


def check_marks(ink: np.ndarray, text: str, font: Font) -> str:
    """Puts on each vowel the tone mark that is really drawn above or below it.

    Readers often drop a mark or take one for another on heavy display type:
    LÀ GÌ comes back as LÀ GI, KHUYẾN as KHUYÉN. The marks are in the ink, so
    each spelling of a vowel is drawn in the matched font, laid on the line
    the way the unmarked letters fit it, and the one whose marks land on ink
    and nowhere else wins. Spellings differ only where their marks do, so
    the letters themselves, however well the font fits, cancel out.
    """
    # Only vowels: the bar of Đ lies inside the letter, where heavier type than the
    # matched font would always seem to have ink for it.
    positions = [i for i, letter in enumerate(text) if letter.lower() in _FAMILY and letter.lower() not in "dđ"]
    box = _bbox(ink)
    if not positions or box is None or not (path := FONT_DIR / font.file).exists():
        return text
    x0, y0, x1, y1 = box
    # Small type is enlarged too: its marks are only a few pixels across.
    scale = MARK_WORK_HEIGHT / (y1 - y0)
    width, height = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
    resample = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    seen = cv2.resize(ink[y0:y1, x0:x1].astype(np.float32), (width, height), interpolation=resample) > 0.5
    near_ink = cv2.dilate(seen.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    def base(letter: str) -> str:
        family = _FAMILY.get(letter.lower())
        return letter if family is None else (family[0].upper() if letter.isupper() else family[0])

    face = ImageFont.truetype(str(path), FIT_SIZE)
    plain = "".join(base(letter) for letter in text)
    left, top, right, bottom = face.getbbox(plain, anchor="ls")
    margin = FIT_SIZE
    size = (right - left + 2 * margin, bottom - top + 2 * margin)
    origin = (margin - left, margin - top)
    drawn_plain = _draw(face, plain, size, origin)
    plain_box = _bbox(drawn_plain)
    if plain_box is None:
        return text
    px0, py0, px1, py1 = plain_box
    sx = width / (px1 - px0)

    def place(drawn: np.ndarray, sy: float, shift: float) -> np.ndarray:
        matrix = np.float32([[sx, 0, -px0 * sx], [0, sy, shift - py0 * sy]])
        return cv2.warpAffine(drawn.astype(np.float32), matrix, (width, height), flags=cv2.INTER_LINEAR) > 0.5

    # Fit the unmarked letters: the marks are what is left over.
    best: tuple[float, float, float] | None = None
    for stretch in np.linspace(0.8, 1.25, 10):
        sy = sx * float(stretch)
        tall = (py1 - py0) * sy
        for shift in np.arange(min(0.0, height - tall) - 2, max(0.0, height - tall) + 3):
            placed = place(drawn_plain, sy, float(shift))
            fit = float((placed & seen).sum()) / max(int((placed | seen).sum()), 1)
            if best is None or fit > best[0]:
                best = (fit, sy, float(shift))
    if best is None or best[0] < MARK_MIN_FIT:
        return text
    _, sy, shift = best

    current = text
    nudge = max(1, round(MARK_NUDGE * height))
    # A second pass lets a letter take a hat first and its tone next.
    for i in positions + positions:
        # Each spelling of the letter is drawn alone at the same pen position: all
        # that differs between two of them is then the letter itself.
        pen = (origin[0] + round(face.getlength(plain[:i])), origin[1])
        start = (pen[0] - px0) * sx
        end = (origin[0] + face.getlength(plain[: i + 1]) - px0) * sx
        pad = 0.15 * (end - start)
        w0, w1 = max(0, int(start - pad)), min(width, int(math.ceil(end + pad)))
        c0, c1 = max(0, w0 - nudge), min(width, w1 + nudge)
        if w1 - w0 < 2:
            continue
        window = np.zeros((height, c1 - c0), bool)
        window[:, w0 - c0 : w1 - c0] = True
        seen_here, near_here = seen[:, c0:c1], near_ink[:, c0:c1]
        here = place(_draw(face, current[i], size, pen), sy, shift)[:, c0:c1] & window
        # Letter widths differ between fonts and spellings, so the letter may sit a
        # little aside. Where it sits is read from the letter, not from its marks.
        offset = [0, 0]
        for axis in (1, 0):
            best_fit = -1.0
            for step in range(-nudge, nudge + 1):
                trial_offset = list(offset)
                trial_offset[axis] = step
                moved = np.roll(here, tuple(trial_offset), axis=(0, 1))
                fit = float((moved & seen_here).sum()) / max(int((moved | (seen_here & window)).sum()), 1)
                if fit > best_fit:
                    best_fit, best_step = fit, step
            offset[axis] = best_step
        offset = tuple(offset)
        family = _FAMILY[current[i].lower()]
        winner, winner_gain = None, 0.0
        for other in family.upper() if current[i].isupper() else family:
            # A font without the letter draws a box, which says nothing about marks.
            if other == current[i] or not _has_glyph(font.file, other):
                continue
            there = place(_draw(face, other, size, pen), sy, shift)[:, c0:c1] & window
            added, removed = there & ~here, here & ~there
            differ = int(added.sum() + removed.sum())
            if differ < MARK_MIN_DIFFERENCE:
                continue
            gain = _mark_gain(np.roll(added, offset, axis=(0, 1)), np.roll(removed, offset, axis=(0, 1)), near_here)
            # The spelling that explains the most ink wins, if most of its change is right.
            if gain >= MARK_MIN_GAIN * differ and gain > winner_gain:
                winner, winner_gain = other, gain
        if winner is not None:
            current = current[:i] + winner + current[i + 1 :]
    if current != text:
        log.info("Read the marks on %r as %r", text, current)
    return current


def _separate(crop: np.ndarray, rim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Splits a text crop into (text colour, background colour, alpha)."""
    samples = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(samples, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(crop.shape[:2])
    border = np.ones(labels.shape, bool)
    border[rim:-rim, rim:-rim] = False
    background_label = int(np.bincount(labels[border], minlength=2).argmax())
    is_text = labels != background_label
    share = float(is_text.mean())
    if not 0.03 <= share <= 0.75:
        return None
    foreground = np.median(crop[is_text], axis=0).astype(np.float32)
    background = np.median(crop[~is_text], axis=0).astype(np.float32)
    direction = foreground - background
    if float(np.linalg.norm(direction)) < MIN_CONTRAST:
        return None
    # How far along the background -> text colour line each pixel sits.
    progress = ((crop.astype(np.float32) - background) * direction).sum(axis=2) / float((direction**2).sum())
    return foreground, background, np.clip((progress - 0.15) / 0.7, 0, 1).astype(np.float32)


def extract_text(rgb: np.ndarray) -> tuple[list[Layer], np.ndarray]:
    """Returns (text layers, the picture with that text erased)."""
    height, width = rgb.shape[:2]
    layers: list[Layer] = []
    hole = np.zeros((height, width), bool)

    for corners, content, confidence in engine.read_text(rgb):
        content = content.strip()
        if confidence < MIN_CONFIDENCE or len(content) < 2 or len(layers) >= MAX_TEXT_LAYERS:
            continue
        quad = np.array(corners, np.float32)
        line_width = round(max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3])))
        line_height = round(max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1])))
        if line_height < MIN_LINE_HEIGHT or line_width < 2:
            continue

        # Straighten the line, keeping a rim of background around it.
        pad = max(3, round(line_height * 0.15))
        target = np.array(
            [[pad, pad], [pad + line_width, pad], [pad + line_width, pad + line_height], [pad, pad + line_height]],
            np.float32,
        )
        forward = cv2.getPerspectiveTransform(quad, target)
        size = (line_width + 2 * pad, line_height + 2 * pad)
        crop = cv2.warpPerspective(rgb, forward, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        separated = _separate(crop, pad)
        if separated is None:
            continue
        foreground, _, alpha = separated
        if not (alpha > 0.5).any():
            continue

        if confidence < READ_AGAIN:
            content = _merge_readings(engine.read_line(crop), content, confidence) or content
        content = check_marks(alpha > 0.5, content, match_font(alpha > 0.5, content)[0])
        font, font_size, baseline_x, baseline_y, overlap, stretch = match_font(alpha > 0.5, content)
        # Misread words and display fonts render nothing like the ink. Replacing
        # them would corrupt the picture, so they stay graphics for the segmenter.
        if overlap < MIN_INK_OVERLAP:
            log.info("Keeping %r as a graphic: rendered ink overlap %.2f", content, overlap)
            continue
        inverse = np.linalg.inv(forward)
        origin = cv2.perspectiveTransform(np.array([[[baseline_x, baseline_y]]], np.float32), inverse)[0, 0]
        angle = math.degrees(math.atan2(float(quad[1][1] - quad[0][1]), float(quad[1][0] - quad[0][0])))

        # Back into picture space, only over this line's bounding box.
        x_min, y_min = np.floor(quad.min(axis=0)).astype(int)
        x_max, y_max = np.ceil(quad.max(axis=0)).astype(int) + 1
        x0, y0, x1, y1 = _pad_box((int(x_min), int(y_min), int(x_max), int(y_max)), pad, width, height)
        shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        placed = cv2.warpPerspective(alpha, shift @ inverse, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)

        rgba = np.zeros((*placed.shape, 4), np.uint8)
        rgba[..., :3] = np.clip(foreground, 0, 255).astype(np.uint8)
        rgba[..., 3] = np.clip(placed * 255 + 0.5, 0, 255).astype(np.uint8)
        layer = _trim(rgba, x0, y0, content)
        layer.kind = "text"
        layer.text = {
            "content": content,
            "fontFamily": font.family,
            "postScriptName": font.postscript,
            "fontWeight": font.weight,
            "fontSize": round(font_size, 2),
            "scaleX": round(stretch, 4),
            "color": [int(c) for c in np.clip(foreground, 0, 255)],
            "angle": round(angle, 2),
            "x": round(float(origin[0]), 2),
            "y": round(float(origin[1]), 2),
        }
        layers.append(layer)

        grow = max(2, round(line_height * 0.1))
        region = hole[y0:y1, x0:x1]
        region |= _dilate(placed > 0.15, grow)

    if not layers:
        return [], rgb
    return layers, inpaint_region(rgb, hole)


def label_words(layers: list[Layer]) -> None:
    """Reads the words the first OCR pass could not, now that they stand alone.

    A headline over busy artwork is hard to read in place. Once segmentation
    has lifted it out, the same letters sit on plain white. The layer keeps its
    exact pixels and simply gains the words, so it can be edited later.
    """
    for layer in layers:
        if not layer.is_word or layer.kind != "raster":
            continue
        rgba = layer.rgba
        alpha = rgba[..., 3:].astype(np.float32) / 255
        picture = np.clip(alpha * rgba[..., :3] + (1 - alpha) * 255, 0, 255).astype(np.uint8)
        pad = max(8, rgba.shape[0] // 4)
        framed = cv2.copyMakeBorder(picture, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        ink = rgba[..., 3] > 127
        if not ink.any():
            continue
        # Two readers: EasyOCR knows Vietnamese, TrOCR knows heavy display type.
        found = sorted(engine.read_text(framed), key=lambda item: float(np.array(item[0])[:, 0].min()))
        toned = " ".join(item[1].strip() for item in found).strip()
        confidence = float(np.mean([item[2] for item in found])) if found else 0.0
        content = _merge_readings(engine.read_line(framed), toned, confidence)
        if sum(character.isalnum() for character in content) < MIN_WORD_LETTERS:
            continue
        content = check_marks(ink, content, match_font(ink, content)[0])
        font, font_size, x, y, overlap, stretch = match_font(ink, content)
        # Shapes that only look like a row of letters draw nothing like any spelling.
        if overlap < MIN_WORD_OVERLAP:
            log.info("Keeping %r as a graphic: rendered ink overlap %.2f", content, overlap)
            continue
        layer.kind = "text"
        layer.name = content
        layer.text = {
            "content": content,
            "fontFamily": font.family,
            "postScriptName": font.postscript,
            "fontWeight": font.weight,
            "fontSize": round(font_size, 2),
            "scaleX": round(stretch, 4),
            "color": [int(c) for c in np.median(rgba[ink][:, :3], axis=0)],
            "angle": 0.0,
            "x": round(layer.left + float(x), 2),
            "y": round(layer.top + float(y), 2),
        }
