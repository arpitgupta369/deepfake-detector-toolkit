#!/usr/bin/env python3
"""
deepfake-detector-toolkit
Image forensics for tamper / deepfake screening.

Signals implemented (all explainable, no black-box model):
  1. Error-Level Analysis (ELA)          -- splice / paste detection on JPEGs
  2. Noise + edge inconsistency map      -- region-to-region residual variance
  3. EXIF metadata forensics             -- editing-software signatures, stripped meta
  4. Double-JPEG / recompression hint    -- quant-table quality estimate + error curve

Output:
  - manipulation-likelihood score (0-100) with a per-signal breakdown
  - an ELA heatmap PNG saved next to the input (or into --out)

Educational / defensive use only. A score is a screening aid, NOT proof of
manipulation. See README "Disclaimer".
"""
from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ExifTags

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Standard JPEG luminance quantization table (ITU-T T.81, Annex K).
STD_LUMA_QT = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.float64)

# Editing / rendering software strings that commonly appear in EXIF "Software".
EDITOR_SIGNATURES = (
    "photoshop", "gimp", "lightroom", "affinity", "paint.net", "pixelmator",
    "snapseed", "picsart", "facetune", "faceapp", "topaz", "luminar",
    "canva", "figma", "krita", "inkscape", "coreldraw", "aftershot",
    "midjourney", "stable diffusion", "dall-e", "dall e", "firefly",
    "gan", "deepfake", "faceswap",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_rgb(path: str) -> Image.Image:
    img = Image.open(path)
    img.load()
    return img


def _to_gray_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Error-Level Analysis
# ---------------------------------------------------------------------------

def error_level_analysis(img: Image.Image, quality: int = 90, scale: int = 15):
    """Recompress at a known JPEG quality and amplify the per-pixel delta.

    Returns (heatmap_rgb_image, stats_dict).
    Genuine single-compression regions share a similar low error floor.
    Pasted / retouched regions light up as high-error "hot" areas.
    """
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf)

    ela = ImageChops.difference(rgb, recompressed)
    ela_arr = np.asarray(ela, dtype=np.float64)

    # Per-pixel error magnitude (max across channels), amplified for display.
    err = ela_arr.max(axis=2)
    amp = np.clip(err * scale, 0, 255).astype(np.uint8)

    # Colorize: blue (cold / low error) -> red (hot / high error).
    heat = _colorize(amp)

    mean = float(err.mean())
    p99 = float(np.percentile(err, 99))
    std = float(err.std())
    # Concentration: how much the top 1% of error exceeds the mean floor.
    concentration = (p99 - mean) / (mean + 1e-6)
    stats = {
        "mean_error": round(mean, 3),
        "p99_error": round(p99, 3),
        "std_error": round(std, 3),
        "hotspot_concentration": round(concentration, 3),
    }
    return heat, stats


def _colorize(gray_u8: np.ndarray) -> Image.Image:
    """Map a 0-255 grayscale error map to a blue->green->red heatmap."""
    g = gray_u8.astype(np.float64) / 255.0
    r = np.clip(1.5 * g - 0.25, 0, 1)
    b = np.clip(1.0 - 1.5 * g, 0, 1)
    grn = np.clip(1.0 - np.abs(g - 0.5) * 2.0, 0, 1)
    rgb = np.stack([r, grn, b], axis=2)
    return Image.fromarray((rgb * 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------------------
# 2. Noise / edge inconsistency
# ---------------------------------------------------------------------------

def noise_inconsistency(img: Image.Image, grid: int = 4):
    """Split into a grid; measure high-frequency noise residual per cell.

    Authentic photos have a fairly uniform sensor-noise floor. Spliced content
    from a different source (or an AI-smoothed face) breaks that uniformity, so
    the variance of per-cell noise energy rises.
    """
    gray = _to_gray_array(img)
    blurred = np.asarray(
        img.convert("L").filter(ImageFilter.GaussianBlur(2)), dtype=np.float64
    )
    residual = gray - blurred  # high-frequency component

    h, w = residual.shape
    ch, cw = max(1, h // grid), max(1, w // grid)
    energies = []
    for gy in range(grid):
        for gx in range(grid):
            cell = residual[gy * ch:(gy + 1) * ch, gx * cw:(gx + 1) * cw]
            if cell.size:
                energies.append(float(cell.std()))
    energies = np.array(energies) if energies else np.array([0.0])
    mean_e = float(energies.mean()) + 1e-6
    # Coefficient of variation across cells -> higher means less uniform.
    cov = float(energies.std() / mean_e)
    stats = {
        "cells": len(energies),
        "noise_floor": round(mean_e, 3),
        "noise_cov": round(cov, 3),
        "min_cell": round(float(energies.min()), 3),
        "max_cell": round(float(energies.max()), 3),
    }
    return stats


# ---------------------------------------------------------------------------
# 3. EXIF metadata forensics
# ---------------------------------------------------------------------------

def exif_forensics(img: Image.Image):
    findings = []
    software = None
    make = model = None
    stripped = True

    try:
        exif = img.getexif()
    except Exception:
        exif = None

    tagmap = {v: k for k, v in ExifTags.TAGS.items()}
    if exif:
        stripped = len(exif) == 0
        for tag_id, value in exif.items():
            name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if name == "Software":
                software = str(value)
            elif name == "Make":
                make = str(value)
            elif name == "Model":
                model = str(value)

    if not exif or len(exif) == 0:
        findings.append("No EXIF metadata present (stripped or synthetic image).")
        stripped = True
    else:
        stripped = False

    editor_hit = None
    if software:
        low = software.lower()
        for sig in EDITOR_SIGNATURES:
            if sig in low:
                editor_hit = software
                findings.append(
                    f"EXIF 'Software' names an editor/generator: {software!r}.")
                break
        else:
            findings.append(f"EXIF 'Software': {software!r}.")

    if (make or model) and not editor_hit:
        findings.append(
            f"Camera signature present (Make={make!r}, Model={model!r}).")
    if not make and not model and not stripped:
        findings.append("No camera Make/Model despite other EXIF present.")

    stats = {
        "stripped": stripped,
        "software": software,
        "editor_signature": editor_hit,
        "camera_make": make,
        "camera_model": model,
        "findings": findings,
    }
    return stats


# ---------------------------------------------------------------------------
# 4. Double-JPEG / recompression hint
# ---------------------------------------------------------------------------

def estimate_quality_from_qtables(img: Image.Image):
    """Estimate JPEG quality by matching the luminance quant table to the
    standard scaled tables for q in 1..100. Returns (quality, matched?)."""
    qt = getattr(img, "quantization", None)
    if not qt or 0 not in qt:
        return None, False
    measured = np.array(qt[0], dtype=np.float64)
    if measured.size != 64:
        return None, False

    best_q, best_err = None, None
    for q in range(1, 101):
        scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
        expected = np.floor((STD_LUMA_QT * scale + 50) / 100.0)
        expected = np.clip(expected, 1, 255)
        err = float(np.abs(expected - measured).mean())
        if best_err is None or err < best_err:
            best_err, best_q = err, q
    return best_q, best_err is not None and best_err < 2.0


def recompression_curve(img: Image.Image):
    """Recompress across a range of qualities; a pronounced error minimum below
    the top of the range hints the pixels were already JPEG-compressed."""
    rgb = img.convert("RGB")
    base = np.asarray(rgb, dtype=np.float64)
    qualities = list(range(55, 100, 5))
    errors = []
    for q in qualities:
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=q)
        buf.seek(0)
        r = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float64)
        errors.append(float(np.abs(base - r).mean()))
    errors = np.array(errors)
    min_idx = int(errors.argmin())
    dip_quality = qualities[min_idx]
    # A dip strictly inside the range (not at either end) is the interesting case.
    interior_dip = 0 < min_idx < len(qualities) - 1
    return {
        "qualities": qualities,
        "errors": [round(e, 3) for e in errors.tolist()],
        "dip_quality": dip_quality,
        "interior_dip": interior_dip,
    }


def double_jpeg_hint(img: Image.Image):
    est_q, matched = estimate_quality_from_qtables(img)
    curve = recompression_curve(img)
    hint = False
    notes = []
    if est_q is not None:
        notes.append(f"Estimated JPEG quality from quant tables: ~{est_q}.")
        if est_q < 92:
            notes.append("Quality well below re-save default -> prior compression likely.")
    if curve["interior_dip"]:
        hint = True
        notes.append(
            f"Recompression error dips at Q~{curve['dip_quality']} "
            "(interior minimum) -> double-compression signature.")
    return {
        "estimated_quality": est_q,
        "qtable_matched": matched,
        "double_compression_hint": hint,
        "curve": curve,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def compute_score(ela_stats, noise_stats, exif_stats, dj_stats):
    """Blend the signals into a 0-100 manipulation-likelihood score with a
    transparent per-signal contribution breakdown."""
    contributions = {}

    # ELA hotspot concentration: 0 (uniform) .. ~5+ (strong local hotspots).
    ela_c = min(ela_stats["hotspot_concentration"] / 6.0, 1.0)
    contributions["ela_hotspots"] = round(ela_c * 30, 1)

    # Noise coefficient of variation across the grid.
    noise_c = min(max(noise_stats["noise_cov"] - 0.25, 0) / 0.75, 1.0)
    contributions["noise_inconsistency"] = round(noise_c * 25, 1)

    # EXIF signals.
    exif_pts = 0.0
    if exif_stats["editor_signature"]:
        exif_pts = 1.0
    elif exif_stats["stripped"]:
        exif_pts = 0.55
    contributions["exif_forensics"] = round(exif_pts * 25, 1)

    # Double compression.
    dj_pts = 1.0 if dj_stats["double_compression_hint"] else (
        0.4 if (dj_stats["estimated_quality"] or 100) < 88 else 0.0)
    contributions["double_jpeg"] = round(dj_pts * 20, 1)

    total = round(min(sum(contributions.values()), 100.0), 1)
    if total < 25:
        verdict = "LIKELY AUTHENTIC"
    elif total < 55:
        verdict = "INCONCLUSIVE - manual review advised"
    else:
        verdict = "SUSPICIOUS - signs of manipulation"
    return total, verdict, contributions


# ---------------------------------------------------------------------------
# Optional video frame sampling (guarded behind OpenCV availability)
# ---------------------------------------------------------------------------

def sample_video_frames(path: str, out_dir: str, every: int = 30):
    try:
        import cv2  # noqa: F401
    except Exception:
        print("[video] OpenCV (cv2) not installed -> skipping frame sampling.")
        print("        Install with: pip install opencv-python")
        return []
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(path)
    saved = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            fp = os.path.join(out_dir, f"frame_{i:06d}.jpg")
            cv2.imwrite(fp, frame)
            saved.append(fp)
        i += 1
    cap.release()
    print(f"[video] sampled {len(saved)} frames -> {out_dir}")
    return saved


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def analyze(path: str, out_dir: str | None = None, quiet: bool = False):
    img = _load_rgb(path)
    is_jpeg = (img.format or "").upper() in ("JPEG", "JPG")

    heat, ela_stats = error_level_analysis(img)
    noise_stats = noise_inconsistency(img)
    exif_stats = exif_forensics(img)
    dj_stats = double_jpeg_hint(img)

    score, verdict, contributions = compute_score(
        ela_stats, noise_stats, exif_stats, dj_stats)

    out_dir = out_dir or os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    heat_path = os.path.join(out_dir, f"{base}_ela_heatmap.png")
    heat.save(heat_path)

    report = {
        "file": path,
        "is_jpeg": is_jpeg,
        "score": score,
        "verdict": verdict,
        "contributions": contributions,
        "ela": ela_stats,
        "noise": noise_stats,
        "exif": exif_stats,
        "double_jpeg": dj_stats,
        "ela_heatmap": heat_path,
    }
    if not quiet:
        _print_report(report)
    return report


def _bar(pct: float, width: int = 30) -> str:
    fill = int(round(pct / 100.0 * width))
    return "[" + "#" * fill + "-" * (width - fill) + "]"


def _print_report(r: dict):
    print("=" * 66)
    print(" DEEPFAKE / TAMPER SCREENING REPORT")
    print("=" * 66)
    print(f" File            : {r['file']}")
    print(f" JPEG source     : {r['is_jpeg']}")
    print("-" * 66)
    print(f" SCORE           : {r['score']:>5} / 100  {_bar(r['score'])}")
    print(f" VERDICT         : {r['verdict']}")
    print("-" * 66)
    print(" Signal contributions:")
    for k, v in r["contributions"].items():
        print(f"   {k:<22} {v:>5} pts")
    print("-" * 66)
    print(" ELA:", r["ela"])
    print(" Noise:", r["noise"])
    print(" Double-JPEG:")
    for n in r["double_jpeg"]["notes"] or ["(no notes)"]:
        print("   -", n)
    print(" EXIF findings:")
    for f in r["exif"]["findings"] or ["(none)"]:
        print("   -", f)
    print("-" * 66)
    print(f" ELA heatmap saved -> {r['ela_heatmap']}")
    print("=" * 66)


# ---------------------------------------------------------------------------
# Sample generation + demo
# ---------------------------------------------------------------------------

def make_sample_image(path: str) -> str:
    """Draw a synthetic 'photo' and splice a foreign patch into it so the
    forensics have something real to find. Saved as JPEG."""
    from PIL import ImageDraw

    rng = np.random.default_rng(42)
    w, h = 512, 384
    # Smooth gradient background + sensor-like noise -> plausible 'camera' base.
    yy, xx = np.mgrid[0:h, 0:w]
    base = (80 + 120 * (xx / w) + 40 * np.sin(yy / 40.0)).clip(0, 255)
    base = np.stack([base, base * 0.9, base * 0.7], axis=2)
    base += rng.normal(0, 4, base.shape)  # uniform low sensor noise
    base = base.clip(0, 255).astype(np.uint8)
    img = Image.fromarray(base, "RGB")

    d = ImageDraw.Draw(img)
    d.ellipse([180, 120, 330, 270], fill=(210, 180, 150))  # a "face" blob
    d.rectangle([40, 300, 180, 360], fill=(60, 90, 140))

    # First-generation JPEG.
    tmp = io.BytesIO()
    img.save(tmp, "JPEG", quality=95)
    tmp.seek(0)
    img = Image.open(tmp).convert("RGB")

    # Splice: paste a much smoother, differently-compressed patch (the "fake").
    patch = Image.new("RGB", (170, 140), (200, 170, 150))
    pd = ImageDraw.Draw(patch)
    pd.ellipse([12, 12, 158, 128], fill=(225, 200, 178))  # over-smooth region
    pbuf = io.BytesIO()
    patch.save(pbuf, "JPEG", quality=42)  # very different quantization / smoothing
    pbuf.seek(0)
    patch = Image.open(pbuf).convert("RGB")
    img.paste(patch, (205, 140))

    # Write realistic EXIF: a camera Make/Model plus an editor "Software" tag,
    # i.e. a photo that was later opened in an editor and spliced. Re-saving the
    # composite at a moderate quality leaves the pasted patch as an ELA hotspot.
    exif = Image.Exif()
    exif[271] = "DemoCam"                       # Make
    exif[272] = "DFK-1"                         # Model
    exif[305] = "Adobe Photoshop 25.3 (demo)"   # Software  -> editor signature
    img.save(path, "JPEG", quality=88, exif=exif)
    return path


def run_demo():
    here = os.path.dirname(os.path.abspath(__file__))
    samples = os.path.join(here, "samples")
    out = os.path.join(here, "output")
    os.makedirs(samples, exist_ok=True)
    sample = os.path.join(samples, "sample_spliced.jpg")
    if not os.path.exists(sample):
        print(f"[demo] generating bundled sample image -> {sample}")
        make_sample_image(sample)
    else:
        print(f"[demo] using existing sample -> {sample}")
    print("[demo] analyzing...\n")
    analyze(sample, out_dir=out)
    print("\n[demo] done. Open the ELA heatmap to see the spliced patch light up.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="Image forensics toolkit for deepfake / tamper screening.")
    p.add_argument("image", nargs="?", help="path to an image (JPEG recommended)")
    p.add_argument("--out", help="directory for the ELA heatmap output")
    p.add_argument("--demo", action="store_true",
                   help="generate a bundled sample image and analyze it")
    p.add_argument("--video", help="optional: sample frames from a video "
                                    "(requires opencv-python)")
    p.add_argument("--every", type=int, default=30,
                   help="video frame sampling interval (default 30)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.demo:
        run_demo()
        return 0
    if args.video:
        out = args.out or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "output", "frames")
        sample_video_frames(args.video, out, every=args.every)
        return 0
    if not args.image:
        build_parser().print_help()
        return 1
    if not os.path.exists(args.image):
        print(f"error: file not found: {args.image}", file=sys.stderr)
        return 2
    analyze(args.image, out_dir=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
