"""CPU pair matching by FFT mask correlation and adjacent-pixel RGB continuity."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

from .common import inverse, rotation, translation


CROSS = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)


@dataclass
class Match:
    target: str
    source: str
    transform: np.ndarray  # source local -> target local
    score: float
    contact: int
    color_mse: float

    def to_dict(self):
        return {"target": self.target, "source": self.source,
                "source_to_target": self.transform.tolist(), "score": self.score,
                "contact_edges": self.contact, "color_mse": self.color_mse}


def correlate(a, b):
    return signal.fftconvolve(a, b[::-1, ::-1], mode="full")


def perimeter(mask):
    values = mask.astype(float)
    return float(np.sum(values * (4 - ndimage.convolve(values, CROSS, mode="constant"))))


def score_maps(target, source, k, color_weight):
    """All integer translations of a rotated source, including outside the target bbox."""
    a = np.pad(target.mask.astype(float), 1)
    b = np.rot90(source.mask, k).astype(float)
    a_rgb = np.pad(target.rgb.astype(float) / 255, ((1, 1), (1, 1), (0, 0))) * a[:, :, None]
    b_rgb = np.rot90(source.rgb, k).astype(float) / 255 * b[:, :, None]
    neighbors = ndimage.convolve(a, CROSS, mode="constant")
    overlap = np.rint(correlate(a, b))
    contact = np.maximum(0, np.rint(correlate(neighbors, b)))
    error = np.zeros_like(contact)
    if color_weight:
        for channel in range(3):
            ac, bc = a_rgb[:, :, channel], b_rgb[:, :, channel]
            error += correlate(ndimage.convolve(ac * ac, CROSS, mode="constant"), b)
            error += correlate(neighbors, bc * bc)
            error -= 2 * correlate(ndimage.convolve(ac, CROSS, mode="constant"), bc)
        error = np.maximum(error, 0) / 3
    mse = np.divide(error, contact, out=np.zeros_like(error), where=contact > 0)
    # A positive reward per contact; exp keeps high-contrast real seams admissible.
    scores = contact * np.exp(-color_weight * mse)
    scores /= np.sqrt(perimeter(target.mask) * perimeter(source.mask))
    return overlap, contact, mse, scores


def pair_candidates(target, source, rotations="quarter", top_k=8,
                    min_contact=6, color_weight=3.0):
    matches = []
    for k in (range(4) if rotations == "quarter" else (0,)):
        overlap, contact, mse, scores = score_maps(target, source, k, color_weight)
        scores[(overlap > 0) | (contact < min_contact)] = -np.inf
        h, w = np.rot90(source.mask, k).shape
        for _ in range(top_k):
            index = int(np.argmax(scores))
            y, x = np.unravel_index(index, scores.shape)
            if not np.isfinite(scores[y, x]):
                break
            dx, dy = int(x - (w - 1) - 1), int(y - (h - 1) - 1)
            matches.append(Match(target.id, source.id,
                                 translation(dx, dy) @ rotation(source.mask.shape, k),
                                 float(scores[y, x]), int(contact[y, x]), float(mse[y, x])))
            # Keep distinct offsets instead of many almost-identical translations.
            scores[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = -np.inf
    return sorted(matches, key=lambda match: -match.score)


def compute_matches(pieces, rotations="quarter", top_k=8, min_contact=6,
                    color_weight=3.0, progress=None):
    if rotations not in ("none", "quarter"):
        raise ValueError("rotations must be none or quarter")
    if top_k < 1 or min_contact < 1 or not np.isfinite(color_weight) or color_weight < 0:
        raise ValueError("Invalid matching parameters")
    matches = []
    total = len(pieces) * (len(pieces) - 1) // 2
    done = 0
    for i, target in enumerate(pieces):
        for source in pieces[i + 1:]:
            forward = pair_candidates(target, source, rotations, top_k, min_contact, color_weight)
            matches.extend(forward)
            matches.extend(Match(m.source, m.target, inverse(m.transform), m.score,
                                 m.contact, m.color_mse) for m in forward)
            done += 1
            if progress:
                progress(done, total)
    return matches


def intersections(a, b, shift_x=0, shift_y=0):
    """Return intersecting raster views after shifting b, or None."""
    ar, am, ax, ay = a
    br, bm, bx, by = b
    bx, by = bx + shift_x, by + shift_y
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + am.shape[1], bx + bm.shape[1]), min(ay + am.shape[0], by + bm.shape[0])
    if x1 <= x0 or y1 <= y0:
        return None
    aa = np.s_[y0 - ay:y1 - ay, x0 - ax:x1 - ax]
    bb = np.s_[y0 - by:y1 - by, x0 - bx:x1 - bx]
    return ar[aa], am[aa], br[bb], bm[bb]


def placement_stats(a, b, color_weight=3.0):
    """Exact overlap and 4-neighbor contact score for two placed rasters."""
    overlap_views = intersections(a, b)
    overlap = int((overlap_views[1] & overlap_views[3]).sum()) if overlap_views else 0
    contact, error = 0, 0.0
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        views = intersections(a, b, dx, dy)
        if views is None:
            continue
        ar, am, br, bm = views
        shared = am & bm
        contact += int(shared.sum())
        if color_weight and shared.any():
            diff = (ar[shared].astype(float) - br[shared].astype(float)) / 255
            error += float(np.sum(diff * diff) / 3)
    score = contact * np.exp(-color_weight * error / max(1, contact))
    return overlap, contact, float(score)
