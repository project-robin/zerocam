"""Async and sync client for Nace.AI Drex Max v1.1 System One multimodal API."""

from __future__ import annotations

import asyncio
import base64
import email.utils
import io
import json
import math
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import httpx
from PIL import Image, ImageOps

from zerocam.config import (
    DREX_CONFIG,
    DREX_MODEL,
    DREX_MODEL_PREFIX,
    DrexConfig,
    NaceConfig,
    get_nace_config,
)
from zerocam.models import (
    AssemblyAnalysis,
    BodyFeatures,
    DrexBodyDecision,
    DrexQuestionResult,
    DrexTelemetry,
    RfqBundle,
)

# Ordered with the 6 core manufacturing noul checks first so UI gauge strips display them directly.
NOUL_QUESTION_IDS: tuple[str, ...] = (
    "has_image_tight_tolerance",
    "has_thread_or_tap_callout",
    "has_surface_roughness_callout",
    "has_deep_narrow_pocket_risk",
    "has_conflicting_rfq_requirements",
    "requires_human_dfm_escalation",
    "cots_hardware",
)

CHOICE_QUESTION_IDS: tuple[str, ...] = (
    "process",
    "material",
    "surface_finish",
    "thread_spec",
    "part_category",
    "tight_tolerance_value",
    "roughness_ra_value",
)

_TOLERANCE_CHOICE_TO_MM: dict[str, float] = {
    "tol_0.005": 0.005,
    "tol_0.010": 0.010,
    "tol_0.015": 0.015,
    "tol_0.025": 0.025,
    "tol_0.050": 0.050,
}

_RA_CHOICE_TO_UM: dict[str, float] = {
    "ra_0.4": 0.4,
    "ra_0.8": 0.8,
    "ra_1.6": 1.6,
    "ra_3.2": 3.2,
}

_TIGHT_TOL_RE = re.compile(r"(?:±|\+/-)\s*(0?\.\d+)\s*mm\b", re.I)
_RA_VALUE_RE = re.compile(r"\bRa\s*(\d+(?:\.\d+)?)\s*(?:µm|um)?\b", re.I)


def _extract_tight_tolerance_mm_from_text(text: str) -> float | None:
    """Return tightest explicit +/- tolerance (<= 0.05mm) found in text, if any."""
    if not text:
        return None
    vals: list[float] = []
    for m in _TIGHT_TOL_RE.finditer(text):
        try:
            v = float(m.group(1))
            if 0.001 <= v <= 0.05:
                vals.append(v)
        except ValueError:
            continue
    return min(vals) if vals else None


def _extract_ra_um_from_text(text: str) -> float | None:
    """Return finest explicit Ra roughness value (<= 3.2 um) found in text, if any."""
    if not text:
        return None
    vals: list[float] = []
    for m in _RA_VALUE_RE.finditer(text):
        try:
            v = float(m.group(1))
            if 0.1 <= v <= 3.2:
                vals.append(v)
        except ValueError:
            continue
    return min(vals) if vals else None


def _parse_version_tuple(model_name: str, prefix: str) -> tuple[int, ...] | None:
    m = re.match(rf"^{re.escape(prefix)}-v(\d+(?:\.\d+)*)$", model_name.strip())
    if not m:
        return None
    return tuple(int(part) for part in m.group(1).split("."))


def _pick_latest_drex_max_model(
    models_payload: dict[str, Any],
    *,
    prefix: str = DREX_MODEL_PREFIX,
    fallback: str = DREX_MODEL,
) -> str:
    """Select the active latest versioned drex-max* model ID from GET /v1/models."""
    raw_models = models_payload.get("models") or models_payload.get("data") or []
    if not isinstance(raw_models, list):
        return fallback

    versioned: list[tuple[tuple[int, ...], str, str]] = []
    generic_active: list[tuple[str, str]] = []
    latest_alias: str | None = None

    for item in raw_models:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("id") or "").strip()
        if not name:
            continue
        alias_for = item.get("alias_for")
        release_date = str(item.get("release_date") or "")

        if name == "drex-latest" and isinstance(alias_for, str) and alias_for.startswith(prefix):
            latest_alias = alias_for.strip()

        if alias_for is not None:
            continue
        if "finance" in name.lower():
            continue

        ver = _parse_version_tuple(name, prefix)
        if ver is not None:
            versioned.append((ver, release_date, name))
        elif name.startswith(prefix):
            generic_active.append((release_date, name))

    if versioned:
        versioned.sort(key=lambda row: (row[0], row[1]), reverse=True)
        return versioned[0][2]
    if latest_alias:
        return latest_alias
    if generic_active:
        generic_active.sort(key=lambda row: (row[0], row[1]), reverse=True)
        return generic_active[0][1]
    return fallback

_THREAD_SPEC_TO_CALLOUT: dict[str, str] = {
    "m3_0.5": "M3x0.5-6H",
    "m4_0.7": "M4x0.7-6H",
    "m5_0.8": "M5x0.8-6H",
    "m6_1.0": "M6x1.0-6H",
    "m8_1.25": "M8x1.25-6H",
    "m10_1.5": "M10x1.5-6H",
    "m12_1.75": "M12x1.75-6H",
}

_THREAD_REGEX = re.compile(r"(?i)\bM(\d{1,2})\s*[xX×]\s*(\d+(?:\.\d+)?)(?:\s*-\s*\d[GHgh])?\b")
_METRIC_PITCH_DEFAULTS: dict[int, str] = {
    3: "0.5",
    4: "0.7",
    5: "0.8",
    6: "1.0",
    8: "1.25",
    10: "1.5",
    12: "1.75",
}


def extract_thread_callouts_from_text(text: str) -> list[str]:
    """Extract canonical metric thread callouts (e.g. 'M8x1.25-6H') from plain text."""
    if not text:
        return []
    found: list[str] = []
    for m in _THREAD_REGEX.finditer(text):
        dia = int(m.group(1))
        pitch = m.group(2)
        tag = f"M{dia}x{pitch}-6H"
        if tag not in found:
            found.append(tag)
    if not found:
        for m in re.finditer(r"(?i)\bM(3|4|5|6|8|10|12)\b(?:\s*(?:tap|thru|thread|6h))", text):
            dia = int(m.group(1))
            pitch = _METRIC_PITCH_DEFAULTS.get(dia)
            if pitch:
                tag = f"M{dia}x{pitch}-6H"
                if tag not in found:
                    found.append(tag)
    return found


def _describe_thread_callout(callout: str, body: BodyFeatures) -> str:
    """Format thread callout with nominal tap-drill diameter and matching B-Rep hole count."""
    m = _THREAD_REGEX.search(callout)
    if not m:
        return callout
    major = float(m.group(1))
    pitch = float(m.group(2))
    tap_drill = round(max(0.5, major - pitch), 2)
    matched = sum(
        1
        for h in body.holes
        if h.counterbore_diameter_mm is None
        and min(abs(h.diameter_mm - tap_drill), abs(h.diameter_mm - major)) <= 0.45
    )
    if matched > 0:
        return f"{callout} [tap drill {tap_drill:g}mm, {matched}x]"
    return f"{callout} [tap drill {tap_drill:g}mm]"

SCORE_QUESTION_IDS: tuple[str, ...] = (
    "manufacturability_risk",
    "tolerance_tier",
)

_MEDIA_PREFIX_RE = re.compile(r"data:(?:image|audio|video|application)/[^;\s]+;base64,", re.I)
_BASE64_BLOB_RE = re.compile(r"^[A-Za-z0-9+/=\s]{512,}$")
_GENERIC_BODY_TOKENS = frozenset({"part", "body", "solid", "component", "item", "asm", "assembly"})


class DrexApiError(RuntimeError):
    """Structured non-2xx error raised by the Drex System One client."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str = "api_error",
        error_code: str = "unknown",
        request_id: str | None = None,
        param: str | None = None,
        issues: list[dict[str, Any]] | None = None,
        retryable: bool = False,
    ) -> None:
        self.status_code = status_code
        self.error_type = error_type
        self.error_code = error_code
        self.message = message
        self.request_id = request_id
        self.param = param
        self.issues = list(issues or [])
        self.retryable = retryable
        details = f"HTTP {status_code}" if status_code is not None else "Client error"
        req_suffix = f" [request_id={request_id}]" if request_id else ""
        super().__init__(f"{details} ({error_type}/{error_code}): {message}{req_suffix}")


def _compact_json_bytes(payload: Any) -> bytes:
    """Serialize payload into minimal UTF-8 JSON bytes."""
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _estimate_tokens(obj: Any) -> int:
    """Conservatively estimate token count (~3.2 chars/token) to stay safely under 6000."""
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    return max(math.ceil(len(raw) / 3.2), len(raw.split()))


def _sanitize_text(text: str) -> str:
    """Strip any embedded base64 media URI or massive base64 blobs from text fields."""
    if not text:
        return ""
    cleaned = _MEDIA_PREFIX_RE.sub("[redacted-media-uri]", text)
    if _BASE64_BLOB_RE.match(cleaned.strip()):
        return "[redacted-base64-blob]"
    return cleaned


def _sanitize_state_tree(value: Any) -> Any:
    """Recursively ensure no polygon dumps or base64 media sneak into state/questions."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str in {
                "boundary_polygon_2d",
                "island_polygons_2d",
                "outer_contour_2d",
                "inner_cutouts_2d",
                "step_transform_matrix",
            }:
                continue
            sanitized[key_str] = _sanitize_state_tree(v)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_state_tree(item) for item in value]
    if isinstance(value, str):
        return _sanitize_text(value)
    return value


def _round_vec(vec: Sequence[float] | None, decimals: int = 3) -> list[float] | None:
    if vec is None:
        return None
    return [round(float(x), decimals) for x in vec]


def _truncate_email(text: str, max_chars: int) -> str:
    """Truncate long RFQ email text while preserving subject/header and body tail."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 80:
        return text[:max_chars]
    head_len = int(max_chars * 0.6)
    tail_len = max(0, max_chars - head_len - 24)
    return f"{text[:head_len]}\n...[truncated]...\n{text[-tail_len:] if tail_len else ''}"


def _body_tokens(name: str) -> set[str]:
    tokens = {tok for tok in re.split(r"[^a-z0-9]+", name.lower()) if len(tok) >= 3}
    return tokens - _GENERIC_BODY_TOKENS


def _match_pdf_page_by_text(
    body: BodyFeatures,
    rfq: RfqBundle,
    assembly: AssemblyAnalysis | None = None,
) -> tuple[int | None, str | None]:
    """Deterministically match a STEP body to a page in a multi-page PDF via page text/filename."""
    if not rfq.pdf_page_images:
        return None, None
    pages = sorted(rfq.pdf_page_images.items())
    if len(pages) == 1:
        pnum, ppath = pages[0]
        return (pnum, ppath) if Path(ppath).is_file() else (None, None)

    my_name_low = body.name.lower().strip()
    my_name_spaced = re.sub(r"[_\-]+", " ", my_name_low).strip()
    my_tokens = _body_tokens(body.name)

    other_names: list[tuple[str, str, set[str]]] = []
    if assembly is not None:
        for other in assembly.bodies:
            if other.body_id != body.body_id and other.name != body.name:
                on = other.name.lower().strip()
                other_names.append((on, re.sub(r"[_\-]+", " ", on).strip(), _body_tokens(other.name)))
    other_all_tokens = set().union(*(t for _, _, t in other_names)) if other_names else set()
    unique_my_tokens = my_tokens - other_all_tokens

    scored: list[tuple[int, int, str]] = []
    for pnum, ppath in pages:
        if not Path(ppath).is_file():
            continue
        text = (rfq.pdf_page_texts.get(pnum) or "").lower()
        haystack = f"{Path(ppath).stem.lower()} {text}"
        score = 0
        if my_name_low and my_name_low in haystack:
            score += 12
        elif my_name_spaced and len(my_name_spaced) >= 4 and my_name_spaced in haystack:
            score += 10

        hay_tokens = set(re.findall(r"[a-z0-9]+", haystack))
        score += 4 * len(unique_my_tokens & hay_tokens)
        score += 1 * len((my_tokens - unique_my_tokens) & hay_tokens)

        for on, on_sp, _ in other_names:
            if on and on in haystack and on != my_name_low:
                score -= 6
            elif on_sp and len(on_sp) >= 4 and on_sp in haystack and on_sp != my_name_spaced:
                score -= 5
        scored.append((score, pnum, ppath))

    if not scored:
        return None, None
    scored.sort(key=lambda row: row[0], reverse=True)
    best_score, best_page, best_path = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else -999
    if best_score >= 4 and best_score > second_score:
        return best_page, best_path
    return None, None


def _select_images_for_body(
    body: BodyFeatures,
    rfq: RfqBundle,
    assembly: AssemblyAnalysis | None = None,
    multiview_image_path: str | Path | None = None,
    drawing_image_paths: Sequence[str | Path] | None = None,
    max_images: int = 8,
) -> tuple[str | None, list[str]]:
    """Resolve Image 1 (CAD multiview) and Image 2+ (2D drawings) paths for a body."""
    cad_candidate: str | None = None
    for candidate in (
        multiview_image_path,
        body.multiview_png_path,
        body.render_views.get("multiview"),
    ):
        if candidate and Path(candidate).is_file():
            cad_candidate = str(Path(candidate))
            break
    if cad_candidate is None:
        for view_path in body.render_views.values():
            if view_path and Path(view_path).is_file():
                cad_candidate = str(Path(view_path))
                break

    drawing_candidates: list[str] = []
    if drawing_image_paths is not None:
        for p in drawing_image_paths:
            if p and Path(p).is_file():
                drawing_candidates.append(str(Path(p)))
    else:
        existing_drawings = [Path(p) for p in rfq.drawing_png_files if p and Path(p).is_file()]
        my_tokens = _body_tokens(body.name)
        other_tokens_list: list[set[str]] = []
        if assembly is not None and len(assembly.bodies) > 1:
            for other in assembly.bodies:
                if other.body_id != body.body_id and other.name != body.name:
                    toks = _body_tokens(other.name)
                    if toks:
                        other_tokens_list.append(toks)
        if len(rfq.step_files) > 1:
            for sf in rfq.step_files:
                stem = Path(sf).stem
                stem_toks = _body_tokens(stem)
                if stem_toks and stem_toks != my_tokens and stem.lower() != body.name.lower():
                    other_tokens_list.append(stem_toks)

        if other_tokens_list and existing_drawings:
            for dpath in existing_drawings:
                stem_tokens = _body_tokens(dpath.stem)
                matches_me = bool(my_tokens & stem_tokens)
                matches_other = any(bool(ot & stem_tokens) for ot in other_tokens_list)
                # Include if specifically named for this body, or generic (matches no other body/STEP).
                if matches_me or not matches_other:
                    drawing_candidates.append(str(dpath))
        else:
            drawing_candidates = [str(p) for p in existing_drawings]

    slots_for_drawings = max(0, max_images - (1 if cad_candidate else 0))
    return cad_candidate, drawing_candidates[:slots_for_drawings]


def _select_part_email_notes(
    body: BodyFeatures,
    rfq: RfqBundle,
    assembly: AssemblyAnalysis | None = None,
) -> str:
    """Resolve per-part RFQ note file text (e.g. `<stem>_rfq.txt`) when present."""
    if not rfq.email_files:
        return ""
    my_tokens = _body_tokens(body.name)
    if not my_tokens:
        return ""

    other_tokens_list: list[set[str]] = []
    if assembly is not None:
        for other in assembly.bodies:
            if other.body_id != body.body_id and other.name != body.name:
                toks = _body_tokens(other.name)
                if toks:
                    other_tokens_list.append(toks)
    if len(rfq.step_files) > 1:
        for sf in rfq.step_files:
            stem = Path(sf).stem
            toks = _body_tokens(stem)
            if toks and toks != my_tokens and stem.lower() != body.name.lower():
                other_tokens_list.append(toks)

    matched_chunks: list[str] = []
    for raw_path in rfq.email_files:
        ep = Path(raw_path)
        if not ep.is_file():
            continue
        stem_tokens = _body_tokens(ep.stem)
        if not stem_tokens:
            continue
        my_overlap = len(my_tokens & stem_tokens)
        if my_overlap == 0:
            continue
        other_overlap = max((len(ot & stem_tokens) for ot in other_tokens_list), default=0)
        if my_overlap > other_overlap or my_overlap >= len(my_tokens):
            txt = _sanitize_text(ep.read_text(encoding="utf-8", errors="replace")).strip()
            if txt:
                matched_chunks.append(txt)
    return "\n\n".join(matched_chunks)


def _encode_image_to_data_url(
    image_path: Path,
    *,
    max_width_px: int,
    as_jpeg: bool = False,
    jpeg_quality: int = 85,
) -> str:
    """Load an image, resize width <= max_width_px, and return a base64 data URL."""
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        width, height = img.size
        if width > max_width_px and width > 0:
            scale = max_width_px / float(width)
            new_h = max(1, int(round(height * scale)))
            img = img.resize((max_width_px, new_h), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        if as_jpeg:
            if img.mode in ("RGBA", "LA", "P"):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")
            img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            mime = "image/jpeg"
        else:
            if img.mode not in ("RGB", "RGBA", "L"):
                img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
            img.save(buf, format="PNG", optimize=True)
            mime = "image/png"

        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:{mime};base64,{b64}"


def build_part_state(
    body: BodyFeatures,
    rfq: RfqBundle,
    *,
    assembly: AssemblyAnalysis | None = None,
    attached_image_descriptions: dict[str, str] | None = None,
    matched_drawing_page: int | None = None,
    max_state_tokens: int = DREX_CONFIG.max_state_tokens,
) -> dict[str, Any]:
    """Build compact, polygon-free JSON `state` strictly under `max_state_tokens`."""
    target_bbox = body.mcs_bbox or body.bbox
    z_levels = sorted({round(float(f.z_level), 3) for f in body.planar_faces if f.z_level is not None})

    holes_summary = [
        {
            "hole_id": h.hole_id,
            "diameter_mm": round(float(h.diameter_mm), 3),
            "depth_mm": round(float(h.depth_mm), 3),
            "is_through": bool(h.is_through),
            "hole_type": h.hole_type,
            "counterbore_diameter_mm": (
                round(float(h.counterbore_diameter_mm), 3)
                if h.counterbore_diameter_mm is not None
                else None
            ),
            "counterbore_depth_mm": (
                round(float(h.counterbore_depth_mm), 3)
                if h.counterbore_depth_mm is not None
                else None
            ),
            "thread_callout": h.thread_callout,
            "tolerance_callout": h.tolerance_callout,
            "accessible_from": list(h.accessible_from),
            "is_angled": bool(h.is_angled),
            "tilt_from_cardinal_deg": round(float(h.tilt_from_cardinal_deg), 2),
        }
        for h in body.holes
    ]

    pockets_summary = [
        {
            "pocket_id": p.pocket_id,
            "width_mm": round(float(p.width_mm), 3),
            "length_mm": round(float(p.length_mm), 3),
            "depth_mm": round(float(p.depth_mm), 3),
            "min_corner_radius_mm": (
                round(float(p.min_corner_radius_mm), 3)
                if p.min_corner_radius_mm is not None
                else None
            ),
            "depth_to_radius_ratio": (
                round(float(p.depth_to_radius_ratio), 3)
                if p.depth_to_radius_ratio is not None
                else None
            ),
            "depth_to_width_ratio": (
                round(float(p.depth_to_width_ratio), 3)
                if p.depth_to_width_ratio is not None
                else None
            ),
            "is_open": bool(p.is_open),
            "is_stepped": bool(p.is_stepped),
            "has_islands": bool(p.has_islands),
            "accessible_from": list(p.accessible_from),
        }
        for p in body.pockets
    ]

    undercuts_summary = [
        {
            "undercut_id": u.undercut_id,
            "description": u.description,
            "neck_width_mm": u.neck_width_mm,
            "cavity_width_mm": u.cavity_width_mm,
            "overhang_depth_mm": u.overhang_depth_mm,
            "blocked_axes": list(u.blocked_axes),
            "requires_5_axis": bool(u.requires_5_axis),
            "is_unmachinable_3_axis": bool(u.is_unmachinable_3_axis),
        }
        for u in body.undercuts
    ]

    threaded_holes_summary = [
        {
            "thread_id": th.thread_id,
            "major_diameter_mm": round(float(th.major_diameter_mm), 3),
            "pitch_mm": round(float(th.pitch_mm), 3),
            "depth_mm": round(float(th.depth_mm), 3),
            "is_internal": bool(th.is_internal),
            "standard_guess": th.standard_guess,
            "accessible_from": list(th.accessible_from),
        }
        for th in (body.threaded_holes or [])
    ]

    lathe_radii = body.lathe_profile_radii_mm
    if len(lathe_radii) > 16:
        step = max(1, len(lathe_radii) // 16)
        lathe_radii = lathe_radii[::step][:16]

    part_dict: dict[str, Any] = {
        "body_id": body.body_id,
        "name": body.name,
        "solid_index": body.solid_index,
        "dimensions_mm": {
            "dx": round(float(target_bbox.dx), 3),
            "dy": round(float(target_bbox.dy), 3),
            "dz": round(float(target_bbox.dz), 3),
        },
        "volume_mm3": round(float(body.volume_mm3), 3),
        "surface_area_mm2": round(float(body.surface_area_mm2), 3),
        "center_of_mass_mm": _round_vec(body.center_of_mass),
        "face_counts": dict(body.face_counts),
        "planar_faces_count": len(body.planar_faces),
        "planar_z_levels_mm": z_levels[:16],
        "cylindrical_faces_count": len(body.cylindrical_faces),
        "holes_count": len(body.holes),
        "holes": holes_summary,
        "pockets_count": len(body.pockets),
        "pockets": pockets_summary,
        "undercuts_count": len(body.undercuts),
        "undercuts": undercuts_summary,
        "sheet_metal": {
            "is_sheet_metal": bool(body.sheet_metal.is_sheet_metal),
            "thickness_mm": body.sheet_metal.thickness_mm,
            "thickness_uniformity_ratio": round(float(body.sheet_metal.thickness_uniformity_ratio), 4),
            "flat_area_mm2": round(float(body.sheet_metal.flat_area_mm2), 2),
            "bend_count": body.sheet_metal.bend_count,
            "inner_cutouts_count": len(body.sheet_metal.inner_cutouts_2d),
            "hole_cutouts_count": len(body.sheet_metal.hole_cutouts),
        },
        "rotational_symmetry": {
            "is_rotationally_symmetric": bool(body.is_rotationally_symmetric),
            "rotational_symmetry_score": round(float(body.rotational_symmetry_score), 4),
            "rotational_axis": _round_vec(body.rotational_axis),
            "lathe_profile_radii_mm": [
                [round(float(z), 3), round(float(r), 3)] for z, r in lathe_radii
            ],
        },
        "requires_multi_setup": bool(body.requires_multi_setup),
        "accessible_setup_axes": list(body.accessible_setup_axes),
        "recommended_setup_orientations": list(body.recommended_setup_orientations),
        "min_internal_corner_radius_mm": body.min_internal_corner_radius_mm,
        "max_depth_to_radius_ratio": body.max_depth_to_radius_ratio,
        "dfm_geometric_flags": list(body.dfm_geometric_flags),
        "cots_signature_hints": list(body.cots_signature_hints),
    }
    if threaded_holes_summary:
        part_dict["threaded_holes"] = threaded_holes_summary
    if body.has_3d_sloped_surfaces:
        part_dict["has_3d_sloped_surfaces"] = True
        part_dict["sloped_face_count"] = int(body.sloped_face_count)
    if body.obb is not None:
        part_dict["obb_mm"] = {
            "min_dimension_mm": round(float(body.obb.min_dimension_mm), 3),
            "mid_dimension_mm": round(float(body.obb.mid_dimension_mm), 3),
            "max_dimension_mm": round(float(body.obb.max_dimension_mm), 3),
        }

    part_notes = _select_part_email_notes(body, rfq, assembly=assembly)
    rfq_state: dict[str, Any] = {
        "rfq_name": rfq.rfq_name,
        "requested_quantity": rfq.requested_quantity,
        "rush_requested": bool(rfq.rush_requested),
        "material_hints": list(rfq.material_hints),
        "finish_hints": list(rfq.finish_hints),
        "tolerance_hints": list(rfq.tolerance_hints),
        "email_text": _sanitize_text(rfq.raw_email_text),
    }
    if part_notes:
        rfq_state["part_rfq_notes"] = part_notes
    if matched_drawing_page is not None:
        rfq_state["matched_drawing_page"] = int(matched_drawing_page)

    state: dict[str, Any] = {
        "part": part_dict,
        "rfq": rfq_state,
    }
    if assembly is not None:
        state["assembly_context"] = {
            "assembly_name": assembly.assembly_name,
            "body_count": assembly.body_count,
            "part_names": [b.name for b in assembly.bodies[:32]],
        }
    if attached_image_descriptions:
        state["attached_images"] = dict(attached_image_descriptions)

    state = _sanitize_state_tree(state)

    # Compact aggressively if estimated tokens > 5500 (strictly under max_state_tokens=6000).
    soft_limit = min(5500, max_state_tokens - 500)
    if _estimate_tokens(state) > soft_limit:
        email_text = state["rfq"]["email_text"]
        if len(email_text) > 4000:
            state["rfq"]["email_text"] = _truncate_email(email_text, 4000)

    if _estimate_tokens(state) > soft_limit:
        # Keep highest-risk pockets and a representative subset of holes.
        pockets_sorted = sorted(
            state["part"]["pockets"],
            key=lambda p: p.get("depth_to_radius_ratio") or 0.0,
            reverse=True,
        )
        state["part"]["pockets"] = pockets_sorted[:12]
        state["part"]["holes"] = state["part"]["holes"][:16]
        state["part"]["undercuts"] = state["part"]["undercuts"][:12]
        state["part"]["planar_z_levels_mm"] = state["part"]["planar_z_levels_mm"][:8]

    # Iteratively shrink email_text if still above soft_limit.
    for budget_chars in (2000, 1000, 500, 200):
        if _estimate_tokens(state) <= soft_limit:
            break
        state["rfq"]["email_text"] = _truncate_email(state["rfq"]["email_text"], budget_chars)
        if "part_rfq_notes" in state["rfq"] and len(state["rfq"]["part_rfq_notes"]) > budget_chars:
            state["rfq"]["part_rfq_notes"] = _truncate_email(state["rfq"]["part_rfq_notes"], budget_chars)

    if _estimate_tokens(state) >= max_state_tokens:
        state["part"].pop("planar_z_levels_mm", None)
        state["part"]["holes"] = state["part"]["holes"][:6]
        state["part"]["pockets"] = state["part"]["pockets"][:6]
        state.pop("assembly_context", None)

    return state


def build_drex_questions(
    part_name: str = "",
    *,
    has_cad_multiview: bool = True,
    has_drawing: bool = True,
) -> dict[str, dict[str, Any]]:
    """Construct the parallel Drex System One question dictionary.

    All `choice` criteria values are strictly plain strings (or None), never nested dicts.
    The 6 `noul` questions come first so frontend gauge strips display all 6 directly.
    """
    target_label = f"'{part_name}'" if part_name else "this target part"
    if has_cad_multiview and has_drawing:
        image_context = (
            "Examine Image 1 (3D CAD multi-view orthographic/isometric render), Image 2 "
            "(2D engineering drawing, if attached — specifically looking for tight tolerance "
            "callouts such as ±0.015mm, tap/thread callouts such as M6x1.0-6H or M8x1.25-6H, "
            "and surface roughness callouts such as Ra 0.8), state B-Rep metrics, and the RFQ email text."
        )
    elif has_drawing:
        image_context = (
            "Examine the attached 2D engineering drawing (listed in state.attached_images — "
            "specifically looking for tight tolerance callouts such as ±0.015mm, tap/thread "
            "callouts such as M6x1.0-6H or M8x1.25-6H, and surface roughness callouts such as Ra 0.8), "
            "state B-Rep metrics, and the RFQ email text."
        )
    else:
        image_context = (
            "Examine Image 1 (3D CAD multi-view render, if attached), state B-Rep metrics, "
            "and the RFQ email text (note: no 2D engineering drawing is attached for this part)."
        )

    drawing_scope_guard = (
        f"Check the drawing title block / PART label and RFQ notes to ensure callouts apply "
        f"specifically to {target_label} rather than a different part in an assembly."
    )

    questions: dict[str, dict[str, Any]] = {
        "has_image_tight_tolerance": {
            "type": "noul",
            "instructions": (
                f"{image_context} Does Image 2 (2D engineering drawing, when provided) or the RFQ "
                f"specify tight machining tolerances tighter than ±0.05 mm (such as ±0.015mm, "
                f"±0.02mm, or tight bore fits) for {target_label}, as opposed to general "
                f"standard tolerances like ISO 2768-m? {drawing_scope_guard}"
            ),
            "criteria": {
                "true": "Tight dimensional tolerance callout tighter than ±0.05mm (e.g. ±0.015mm) applies to this part",
                "false": "Only standard general tolerances (e.g. ISO 2768-m) or no tight tolerance callout",
            },
        },
        "has_thread_or_tap_callout": {
            "type": "noul",
            "instructions": (
                f"{image_context} Does Image 2 (2D engineering drawing, when provided) or the RFQ "
                f"contain explicit thread or tap callouts (such as M6x1.0-6H, M8x1.25-6H, TAP THRU, "
                f"or threaded hole symbols) for {target_label}? {drawing_scope_guard}"
            ),
            "criteria": {
                "true": "Explicit tapped hole or thread callout (e.g. M6x1.0-6H TAP THRU, TAP M8x1.25-6H) applies to this part",
                "false": "Only smooth clearance, through, or counterbored holes without thread/tap callouts",
            },
        },
        "has_surface_roughness_callout": {
            "type": "noul",
            "instructions": (
                f"{image_context} Does Image 2 (2D engineering drawing, when provided) or the RFQ "
                f"specify an explicit fine surface roughness callout (such as Ra 0.8 µm, Ra 0.4, "
                f"or Ra 1.6) for {target_label}? {drawing_scope_guard}"
            ),
            "criteria": {
                "true": "Explicit surface roughness callout (e.g. Ra 0.8 µm) applies to this part",
                "false": "No explicit Ra surface roughness requirement applies to this part",
            },
        },
        "has_deep_narrow_pocket_risk": {
            "type": "noul",
            "instructions": (
                f"{image_context} Based on state B-Rep metrics (pockets depth_to_radius_ratio, "
                f"depth_to_width_ratio, min_corner_radius_mm, dfm_geometric_flags) and Image 1, "
                f"does {target_label} contain a deep narrow pocket or slot risk (such as "
                f"depth_to_radius_ratio >= 6.0 or extreme high-aspect-ratio slot causing severe tool deflection)?"
            ),
            "criteria": {
                "true": "Part has deep narrow pocket/slot geometry (depth_to_radius_ratio >= 6.0 or narrow deep slot)",
                "false": "All pockets and slots have shallow or moderate depth-to-radius ratios",
            },
        },
        "has_conflicting_rfq_requirements": {
            "type": "noul",
            "instructions": (
                "Inspect the RFQ email text carefully across subject line and body paragraphs. "
                "Does the RFQ contain conflicting, contradictory, or unresolved requirements "
                "(e.g., different materials between Subject vs Body, ambiguous material alternatives "
                "like 'aluminum or sheet steel', or unresolved finish options like 'anodize or passivate or as-machined')?"
            ),
            "criteria": {
                "true": "RFQ contains conflicting subject-vs-body material specs, multiple material options, or ambiguous finish requirements",
                "false": "RFQ email and drawing specifications are consistent and unambiguous",
            },
        },
        "requires_human_dfm_escalation": {
            "type": "noul",
            "instructions": (
                f"{image_context} Should {target_label} be escalated for human DFM or quoting review "
                f"due to angled 5-axis holes or features (holes with is_angled=true, tilt_from_cardinal_deg > 0, "
                f"or ANGLED_5AXIS_FEATURE flag), internal undercuts, extreme pocket depth-to-radius ratios (>= 10), "
                f"unmachinable internal cavities, conflicting RFQ material specs, or unresolvable ambiguity?"
            ),
            "criteria": {
                "true": "Human DFM or estimator escalation is required due to unmachinable geometry (angled 5-axis holes/features, internal undercuts, extreme D:R) or conflicting/ambiguous specs",
                "false": "Part geometry and RFQ requirements are clear and directly manufacturable",
            },
        },
        "process": {
            "type": "choice",
            "instructions": (
                f"{image_context} Select the single primary manufacturing process for {target_label} "
                f"grounded in Image 1 and state B-Rep metrics (undercuts, holes[].is_angled, "
                f"max_depth_to_radius_ratio, rotational_symmetry_score, sheet_metal.is_sheet_metal, "
                f"recommended_setup_orientations). Note: orthogonal side holes on cardinal faces "
                f"(+X/-X/+Y/-Y) are machinable via multi-face indexed 3-axis setups (OP10..OP40)."
            ),
            "criteria": {
                "cnc_3axis_mill": "Prismatic block, bracket, collar, or manifold machinable on a 3-axis CNC vertical mill (1 to 4 orthogonal cardinal setups +Z/-Z/+X/-X/+Y/-Y) with no trapped undercuts, no non-cardinal angled 5-axis holes, and pocket depth_to_radius_ratio < 10",
                "cnc_2axis_lathe": "Rotationally symmetric cylindrical or stepped shaft/bushing (rotational_symmetry_score >= 0.75) suited for 2-axis CNC turning",
                "cnc_mill_turn": "Rotationally symmetric part requiring significant off-axis milling features in addition to turning",
                "laser_sheet_metal": "Uniform thin flat plate or sheet metal part (sheet_metal.is_sheet_metal is true, thickness <= 6mm) suited for 2D laser cutting",
                "unmachinable_requires_5axis_or_edm": "Part has non-cardinal angled 5-axis holes/features (is_angled=true), trapped internal undercuts inaccessible from all 6 cardinal axes, or extreme deep narrow slots (depth_to_radius_ratio >= 10) requiring 5-axis, EDM, or redesign",
            },
        },
        "cots_hardware": {
            "type": "noul",
            "instructions": (
                f"{image_context} Based on Image 1, part name, and state.part.cots_signature_hints, "
                f"is {target_label} standard commercial off-the-shelf (COTS) catalog hardware "
                f"(such as a ball bearing, bearing raceway/ball, stamped mounted bearing unit, socket head cap screw, "
                f"set screw, hex bolt, washer, dowel pin, O-ring, or retaining ring) rather than a custom-machined part?"
            ),
            "criteria": {
                "true": "Standard catalog COTS purchased component (bearing, bearing ball/race, fastener/screw/pin, seal/O-ring/washer)",
                "false": "Custom-engineered part to be CNC machined, turned, or laser-cut in-house",
            },
        },
        "part_category": {
            "type": "choice",
            "instructions": (
                f"{image_context} Classify {target_label} into custom machined vs COTS catalog hardware "
                f"vs custom unmachinable part grounded in Image 1 and state.part.cots_signature_hints."
            ),
            "criteria": {
                "custom_machined": "Custom-engineered CNC machined, turned, or laser-cut sheet metal part to be manufactured in-house",
                "cots_bearing_or_ball": "Commercial off-the-shelf (COTS) ball bearing, bearing raceway/inner ring, mounted bearing housing, or steel bearing ball",
                "cots_fastener_or_pin": "Commercial off-the-shelf (COTS) standard screw, socket head cap screw, set screw, hex bolt, nut, or dowel pin",
                "cots_seal_or_ring": "Commercial off-the-shelf (COTS) O-ring, lip seal, washer, retaining ring, or snap ring",
                "custom_unmachinable": "Custom-engineered part that is unmachinable on 3-axis/lathe/laser (non-cardinal angled 5-axis holes, trapped internal undercuts, or D:R >= 10)",
            },
        },
        "tight_tolerance_value": {
            "type": "choice",
            "instructions": (
                f"{image_context} If Image 2 or the RFQ specifies a tight dimensional tolerance tighter "
                f"than general ISO 2768-m for {target_label}, select the tightest numeric +/- mm value shown."
            ),
            "criteria": {
                "none": "No tight tolerance callout tighter than +/- 0.05mm shown for this part",
                "tol_0.005": "Tight tolerance callout of +/- 0.005mm (5 micron)",
                "tol_0.010": "Tight tolerance callout of +/- 0.010mm (10 micron)",
                "tol_0.015": "Tight tolerance callout of +/- 0.015mm (15 micron)",
                "tol_0.025": "Tight tolerance callout of +/- 0.025mm (25 micron)",
                "tol_0.050": "Precision tolerance callout of +/- 0.050mm (50 micron)",
            },
        },
        "roughness_ra_value": {
            "type": "choice",
            "instructions": (
                f"{image_context} If Image 2 or the RFQ specifies an explicit surface roughness Ra value "
                f"for {target_label}, select the finest numeric Ra (in micrometers) shown."
            ),
            "criteria": {
                "none": "No explicit Ra surface roughness callout shown for this part",
                "ra_0.4": "Explicit Ra 0.4 um surface roughness callout",
                "ra_0.8": "Explicit Ra 0.8 um surface roughness callout",
                "ra_1.6": "Explicit Ra 1.6 um surface roughness callout",
                "ra_3.2": "Explicit Ra 3.2 um surface roughness callout",
            },
        },
        "material": {
            "type": "choice",
            "instructions": (
                f"Determine the engineering material specifically for {target_label} from the RFQ email "
                f"text and 2D drawing (if attached). Apply the assembly-level material from the RFQ "
                f"subject/notes unless the RFQ body explicitly overrides it for {target_label} (such as "
                f"specifying a different alloy for {target_label}) or offers ambiguous alternatives "
                f"specifically for {target_label}."
            ),
            "criteria": {
                "al_6061": "6061 or 6061-T6 aluminum alloy (explicitly specified for this part or inherited from the assembly specification)",
                "al_7075": "7075 or 7075-T6 aluminum alloy",
                "al_5052": "5052 or 5052-H32 aluminum alloy (sheet metal or plate)",
                "ss_304": "304 stainless steel",
                "ss_316": "316 stainless steel",
                "mild_steel_1018": "1018 mild carbon steel",
                "brass_360": "360 free-machining brass",
                "delrin_pom": "Delrin / acetal / POM engineering plastic",
                "unspecified": "Material specifically for this part is omitted everywhere or offers mutually incompatible alternatives for this part (e.g. 'aluminum or sheet steel')",
            },
        },
        "thread_spec": {
            "type": "choice",
            "instructions": (
                f"{image_context} Identify the specific metric thread/tap callout (if any) shown in "
                f"Image 2 or the RFQ text for {target_label}."
            ),
            "criteria": {
                "none": "No metric thread or tap callout present",
                "m3_0.5": "M3 or M3x0.5 metric tapped hole callout (tap drill ~2.5mm)",
                "m4_0.7": "M4 or M4x0.7 metric tapped hole callout (tap drill ~3.3mm)",
                "m5_0.8": "M5 or M5x0.8 metric tapped hole callout (tap drill ~4.2mm)",
                "m6_1.0": "M6 or M6x1.0 metric tapped hole callout (tap drill ~5.0mm)",
                "m8_1.25": "M8 or M8x1.25 metric tapped hole callout (tap drill ~6.8mm)",
                "m10_1.5": "M10 or M10x1.5 metric tapped hole callout (tap drill ~8.5mm)",
                "m12_1.75": "M12 or M12x1.75 metric tapped hole callout (tap drill ~10.2mm)",
                "other": "Another thread or tap callout not listed above",
            },
        },
        "surface_finish": {
            "type": "choice",
            "instructions": (
                f"Examine the RFQ email text and Image 2 (if attached). Select the required surface finish "
                f"specifically for {target_label}."
            ),
            "criteria": {
                "as_machined": "As-machined bare metal finish explicitly specified with no secondary coating",
                "anodize_clear": "Clear anodize or Type II clear anodize explicitly specified",
                "anodize_black": "Black anodize explicitly specified",
                "bead_blast": "Bead blast / glass bead media finish explicitly specified",
                "zinc_plate": "Zinc electroplating explicitly specified",
                "unspecified": "Surface finish is ambiguous (e.g. multiple options listed like anodize or passivate or as-machined) or not specified",
            },
        },
        "manufacturability_risk": {
            "type": "score",
            "instructions": (
                f"{image_context} Rate overall manufacturability and quoting risk for {target_label} "
                f"on the 0-to-4 scale."
            ),
            "criteria": [
                "0 - Low risk: straightforward geometry, clear specs, standard ISO 2768-m tolerances",
                "1 - Low-moderate risk: standard machining with multi-setup or routine hole callouts",
                "2 - Moderate risk: tight tolerances (±0.015mm), tapped threads, Ra 0.8 surface finish, or minor RFQ ambiguity",
                "3 - High risk: deep narrow pocket features (D:R > 6) or major conflicting RFQ material/finish specs",
                "4 - Critical / Unmachinable: internal undercuts, extreme D:R >= 10, or blocked cavities impossible on 3-axis",
            ],
        },
        "tolerance_tier": {
            "type": "score",
            "instructions": (
                f"{image_context} Rate the tightest dimensional or surface tolerance tier required for "
                f"{target_label} on the 0-to-3 scale."
            ),
            "criteria": [
                "0 - Coarse / open tolerances (>= ±0.25mm or ISO 2768-c)",
                "1 - Standard CNC machining tolerances (±0.1mm or ISO 2768-m)",
                "2 - Precision machining tolerances (±0.05mm or ISO 2768-f)",
                "3 - Tight precision tolerances (<= ±0.025mm, e.g. ±0.015mm bore fits or Ra <= 0.8 µm)",
            ],
        },
    }
    return _sanitize_state_tree(questions)


def _parse_retry_after_seconds(header_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (seconds or IMF-fixdate)."""
    if not header_value:
        return None
    raw = header_value.strip()
    try:
        secs = float(raw)
        return max(0.1, min(60.0, secs))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.1, min(60.0, delta))
    except (TypeError, ValueError):
        return None


def _extract_error_from_response(response: httpx.Response) -> DrexApiError:
    """Build a structured DrexApiError from a non-2xx HTTP response without leaking secrets."""
    status_code = response.status_code
    req_id = response.headers.get("x-request-id") or response.headers.get("x-typesafe-request-id")
    err_type = "api_error"
    err_code = f"http_{status_code}"
    msg = response.text[:500] or f"HTTP {status_code}"
    param: str | None = None
    issues: list[dict[str, Any]] = []
    retryable = status_code in DREX_CONFIG.retry_status_codes

    try:
        body = response.json()
        if isinstance(body, dict):
            req_id = body.get("request_id") or req_id
            err = body.get("error")
            if isinstance(err, dict):
                err_type = str(err.get("type") or err_type)
                err_code = str(err.get("code") or err_code)
                msg = str(err.get("message") or msg)
                param = err.get("param")
                if isinstance(err.get("issues"), list):
                    issues = err["issues"]
                if isinstance(err.get("retryable"), bool):
                    retryable = err["retryable"]
    except ValueError:
        pass

    return DrexApiError(
        msg,
        status_code=status_code,
        error_type=err_type,
        error_code=err_code,
        request_id=req_id,
        param=param,
        issues=issues,
        retryable=retryable,
    )


def _score_probabilities_map(ans: dict[str, Any]) -> dict[str, float]:
    """Convert System One ScoreAnswer legend + probabilities into readable {label: prob}."""
    raw_probs = ans.get("probabilities") or {}
    legend = ans.get("legend")
    labels_by_idx: dict[str, str] = {}
    if isinstance(legend, list):
        for i, text in enumerate(legend):
            labels_by_idx[str(i)] = str(text)
    elif isinstance(legend, dict):
        for k, text in legend.items():
            labels_by_idx[str(k)] = str(text)

    mapped: dict[str, float] = {}
    for idx_key, prob in raw_probs.items():
        label = labels_by_idx.get(str(idx_key), f"Level {idx_key}")
        mapped[label] = round(float(prob), 6)
    return mapped


class DrexClient:
    """Sync and async HTTPX client for Nace.AI Drex Max (`POST /v1/systemone`)."""

    _MODEL_CACHE: dict[str, str] = {}

    def __init__(
        self,
        config: NaceConfig | None = None,
        drex_config: DrexConfig | None = None,
        *,
        timeout_sec: float | None = None,
        max_retries: int = 4,
        base_backoff_sec: float = 0.75,
    ) -> None:
        self.config = config or get_nace_config()
        self.drex_config = drex_config or DREX_CONFIG
        self.timeout_sec = timeout_sec if timeout_sec is not None else self.drex_config.timeout_sec
        self.max_retries = max(0, int(max_retries))
        self.base_backoff_sec = max(0.05, float(base_backoff_sec))
        self._active_model: str | None = None

    @property
    def endpoint_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}{self.drex_config.endpoint_path}"

    @property
    def models_endpoint_url(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/v1/models"

    def discover_active_model(self) -> str:
        """Query GET /v1/models once (cached) to pick the active latest drex-max* model ID."""
        if self._active_model:
            return self._active_model
        cache_key = self.config.base_url.rstrip("/")
        if cache_key in self._MODEL_CACHE:
            self._active_model = self._MODEL_CACHE[cache_key]
            return self._active_model
        fallback = self.drex_config.model
        if not self.config.has_api_key:
            self._active_model = fallback
            return fallback
        try:
            with httpx.Client(timeout=min(self.timeout_sec, 10.0)) as client:
                resp = client.get(
                    self.models_endpoint_url,
                    headers={"Authorization": f"Bearer {self.config.api_key}"},
                )
            if resp.status_code == 200:
                picked = _pick_latest_drex_max_model(
                    resp.json(), prefix=DREX_MODEL_PREFIX, fallback=fallback
                )
                self._MODEL_CACHE[cache_key] = picked
                self._active_model = picked
                return picked
        except Exception:
            pass
        self._active_model = fallback
        return fallback

    async def adiscover_active_model(self) -> str:
        """Async variant of discover_active_model (cached per base_url/instance)."""
        if self._active_model:
            return self._active_model
        cache_key = self.config.base_url.rstrip("/")
        if cache_key in self._MODEL_CACHE:
            self._active_model = self._MODEL_CACHE[cache_key]
            return self._active_model
        fallback = self.drex_config.model
        if not self.config.has_api_key:
            self._active_model = fallback
            return fallback
        try:
            async with httpx.AsyncClient(timeout=min(self.timeout_sec, 10.0)) as client:
                resp = await client.get(
                    self.models_endpoint_url,
                    headers={"Authorization": f"Bearer {self.config.api_key}"},
                )
            if resp.status_code == 200:
                picked = _pick_latest_drex_max_model(
                    resp.json(), prefix=DREX_MODEL_PREFIX, fallback=fallback
                )
                self._MODEL_CACHE[cache_key] = picked
                self._active_model = picked
                return picked
        except Exception:
            pass
        self._active_model = fallback
        return fallback

    def _auth_headers(self) -> dict[str, str]:
        if not self.config.has_api_key:
            raise DrexApiError(
                "NACE_API_KEY is not configured in environment or .env",
                status_code=401,
                error_type="authentication_error",
                error_code="missing_api_key",
                retryable=False,
            )
        return {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "X-Nace-Legend": "array",
        }

    def prepare_payload(
        self,
        *,
        state: Any,
        questions: dict[str, dict[str, Any]],
        images: Sequence[str | Path] | None = None,
        model: str | None = None,
    ) -> tuple[dict[str, Any], int, int]:
        """Build, validate, and size-enforce a System One JSON request payload.

        Returns `(payload_dict, payload_bytes_len, image_count)`.
        """
        clean_state = _sanitize_state_tree(state)
        clean_questions = _sanitize_state_tree(questions)

        # Validate plain-string criteria rule for choice questions before sending.
        for qid, qdef in clean_questions.items():
            if qdef.get("type") == "choice":
                crit = qdef.get("criteria")
                if not isinstance(crit, dict) or not crit:
                    raise DrexApiError(
                        f"Choice question '{qid}' must define a non-empty criteria dict",
                        status_code=422,
                        error_type="invalid_request_error",
                        error_code="invalid_value",
                        param=f"questions.{qid}.criteria",
                    )
                for c_key, c_val in crit.items():
                    if c_val is not None and not isinstance(c_val, str):
                        raise DrexApiError(
                            f"Choice criteria '{qid}.{c_key}' must be str or None, got {type(c_val).__name__}",
                            status_code=422,
                            error_type="invalid_request_error",
                            error_code="invalid_value",
                            param=f"questions.{qid}.criteria.{c_key}",
                        )

        state_tokens = _estimate_tokens(clean_state)
        if state_tokens >= self.drex_config.max_state_tokens:
            raise DrexApiError(
                f"State token count ({state_tokens}) exceeds limit ({self.drex_config.max_state_tokens})",
                status_code=422,
                error_type="invalid_request_error",
                error_code="context_length_exceeded",
                param="state",
            )

        selected_paths: list[Path] = []
        for item in list(images or [])[: self.drex_config.max_images]:
            p = Path(item)
            if p.is_file():
                selected_paths.append(p)

        payload: dict[str, Any] = {
            "model": model or self.drex_config.model,
            "state": clean_state,
            "questions": clean_questions,
        }

        if not selected_paths:
            raw_bytes = _compact_json_bytes(payload)
            if len(raw_bytes) >= self.drex_config.max_payload_bytes:
                raise DrexApiError(
                    f"Serialized payload ({len(raw_bytes)} bytes) exceeds {self.drex_config.max_payload_bytes} bytes",
                    status_code=422,
                    error_type="invalid_request_error",
                    error_code="request_too_large",
                )
            return payload, len(raw_bytes), 0

        max_bytes = self.drex_config.max_payload_bytes
        width_limit = self.drex_config.max_image_width_px

        # Try PNG first, then progressively stronger JPEG compression/resizing to guarantee < 4 MiB.
        encoding_attempts: list[tuple[int, bool, int]] = [
            (width_limit, False, 95),
            (width_limit, True, 85),
            (width_limit, True, 70),
            (min(width_limit, 768), True, 70),
            (min(width_limit, 512), True, 60),
        ]

        for target_w, as_jpeg, quality in encoding_attempts:
            encoded_images = [
                _encode_image_to_data_url(
                    p, max_width_px=target_w, as_jpeg=as_jpeg, jpeg_quality=quality
                )
                for p in selected_paths
            ]
            payload["images"] = encoded_images
            raw_bytes = _compact_json_bytes(payload)
            if len(raw_bytes) < max_bytes:
                return payload, len(raw_bytes), len(encoded_images)

        # Fallback: trim extra trailing drawings beyond Image 1 & Image 2 if still over 4 MiB.
        while len(selected_paths) > 1:
            selected_paths = selected_paths[:-1]
            encoded_images = [
                _encode_image_to_data_url(
                    p, max_width_px=min(width_limit, 512), as_jpeg=True, jpeg_quality=55
                )
                for p in selected_paths
            ]
            payload["images"] = encoded_images
            raw_bytes = _compact_json_bytes(payload)
            if len(raw_bytes) < max_bytes:
                return payload, len(raw_bytes), len(encoded_images)

        raise DrexApiError(
            "Unable to fit serialized payload + images under 4 MiB limit",
            status_code=422,
            error_type="invalid_request_error",
            error_code="request_too_large",
            param="images",
        )

    def _compute_backoff(self, attempt: int, response: httpx.Response | None = None) -> float:
        if response is not None:
            ra = _parse_retry_after_seconds(response.headers.get("Retry-After"))
            if ra is not None:
                return ra
        jitter = random.uniform(0.0, 0.25)
        return min(30.0, self.base_backoff_sec * (2**attempt) + jitter)

    def _build_telemetry(
        self,
        data: dict[str, Any],
        *,
        measured_ms: float,
        payload_bytes: int,
        image_count: int,
        retry_count: int,
        status_code: int,
        header_req_id: str | None = None,
        requested_model: str | None = None,
    ) -> DrexTelemetry:
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        total_tokens = input_tokens + output_tokens
        eval_ms = data.get("evaluation_time_ms")
        latency_ms = float(eval_ms) if eval_ms is not None else round(measured_ms, 2)
        cost_usd = round(input_tokens * self.drex_config.cost_per_1m_tokens / 1_000_000.0, 8)
        return DrexTelemetry(
            model=str(data.get("model") or requested_model or self.drex_config.model),
            endpoint=self.drex_config.endpoint_path,
            request_id=data.get("request_id") or header_req_id,
            latency_ms=latency_ms,
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost_usd,
            image_count=image_count,
            payload_bytes=payload_bytes,
            retry_count=retry_count,
            status_code=status_code,
            fallback_used=False,
        )

    def evaluate_raw(
        self,
        *,
        state: Any,
        questions: dict[str, dict[str, Any]],
        images: Sequence[str | Path] | None = None,
        model: str | None = None,
    ) -> tuple[dict[str, Any], DrexTelemetry]:
        """Synchronously call `POST /v1/systemone` with retries and fail-fast handling."""
        headers = self._auth_headers()
        resolved_model = model or self.discover_active_model()
        payload, payload_bytes, image_count = self.prepare_payload(
            state=state, questions=questions, images=images, model=resolved_model
        )
        raw_bytes = _compact_json_bytes(payload)

        last_err: DrexApiError | None = None
        with httpx.Client(timeout=self.timeout_sec) as client:
            for attempt in range(self.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    resp = client.post(self.endpoint_url, content=raw_bytes, headers=headers)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_err = DrexApiError(
                        f"Network error contacting Drex API: {exc}",
                        status_code=None,
                        error_type="transport_error",
                        error_code=type(exc).__name__,
                        retryable=True,
                    )
                    if attempt < self.max_retries:
                        time.sleep(self._compute_backoff(attempt))
                        continue
                    raise last_err from exc

                measured_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    data = resp.json()
                    telemetry = self._build_telemetry(
                        data,
                        measured_ms=measured_ms,
                        payload_bytes=payload_bytes,
                        image_count=image_count,
                        retry_count=attempt,
                        status_code=resp.status_code,
                        header_req_id=resp.headers.get("x-request-id"),
                        requested_model=resolved_model,
                    )
                    return data, telemetry

                err = _extract_error_from_response(resp)
                if resp.status_code in self.drex_config.fail_fast_status_codes:
                    raise err
                if resp.status_code in self.drex_config.retry_status_codes and attempt < self.max_retries:
                    last_err = err
                    time.sleep(self._compute_backoff(attempt, resp))
                    continue
                raise err

        assert last_err is not None
        raise last_err

    async def aevaluate_raw(
        self,
        *,
        state: Any,
        questions: dict[str, dict[str, Any]],
        images: Sequence[str | Path] | None = None,
        model: str | None = None,
    ) -> tuple[dict[str, Any], DrexTelemetry]:
        """Asynchronously call `POST /v1/systemone` with retries and fail-fast handling."""
        headers = self._auth_headers()
        resolved_model = model or await self.adiscover_active_model()
        payload, payload_bytes, image_count = self.prepare_payload(
            state=state, questions=questions, images=images, model=resolved_model
        )
        raw_bytes = _compact_json_bytes(payload)

        last_err: DrexApiError | None = None
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            for attempt in range(self.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    resp = await client.post(self.endpoint_url, content=raw_bytes, headers=headers)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_err = DrexApiError(
                        f"Network error contacting Drex API: {exc}",
                        status_code=None,
                        error_type="transport_error",
                        error_code=type(exc).__name__,
                        retryable=True,
                    )
                    if attempt < self.max_retries:
                        await asyncio.sleep(self._compute_backoff(attempt))
                        continue
                    raise last_err from exc

                measured_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    data = resp.json()
                    telemetry = self._build_telemetry(
                        data,
                        measured_ms=measured_ms,
                        payload_bytes=payload_bytes,
                        image_count=image_count,
                        retry_count=attempt,
                        status_code=resp.status_code,
                        header_req_id=resp.headers.get("x-request-id"),
                        requested_model=resolved_model,
                    )
                    return data, telemetry

                err = _extract_error_from_response(resp)
                if resp.status_code in self.drex_config.fail_fast_status_codes:
                    raise err
                if resp.status_code in self.drex_config.retry_status_codes and attempt < self.max_retries:
                    last_err = err
                    await asyncio.sleep(self._compute_backoff(attempt, resp))
                    continue
                raise err

        assert last_err is not None
        raise last_err

    def _build_pdf_page_match_request(
        self,
        body: BodyFeatures,
        rfq: RfqBundle,
        cad_img: str | None,
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[str], dict[str, tuple[int, str]]]:
        """Build a lightweight Drex multimodal visual page-matching request across multi-page PDFs."""
        max_pages = max(1, self.drex_config.max_images - (1 if cad_img else 0))
        valid_pages = [
            (pnum, ppath)
            for pnum, ppath in sorted(rfq.pdf_page_images.items())
            if ppath and Path(ppath).is_file()
        ][:max_pages]

        ordered_images: list[str] = []
        image_desc: dict[str, str] = {}
        if cad_img:
            ordered_images.append(cad_img)
            image_desc["Image 1"] = f"3D CAD multi-view render of {body.name}"

        criteria: dict[str, str] = {}
        choice_map: dict[str, tuple[int, str]] = {}
        page_text_hints: dict[str, str] = {}
        for pnum, ppath in valid_pages:
            ordered_images.append(ppath)
            img_idx = len(ordered_images)
            choice_key = f"page_{pnum}"
            choice_map[choice_key] = (pnum, ppath)
            image_desc[f"Image {img_idx}"] = f"PDF Page {pnum} 2D engineering drawing ({Path(ppath).name})"
            criteria[choice_key] = (
                f"Image {img_idx} (PDF Page {pnum}) is the 2D engineering drawing corresponding to "
                f"the 3D CAD part '{body.name}' shown in Image 1"
            )
            txt = (rfq.pdf_page_texts.get(pnum) or "").strip()
            if txt:
                page_text_hints[choice_key] = txt[:400]
        criteria["none"] = f"None of the attached PDF pages match '{body.name}'"

        bbox = body.mcs_bbox or body.bbox
        state = {
            "part": {
                "name": body.name,
                "dimensions_mm": {
                    "dx": round(float(bbox.dx), 2),
                    "dy": round(float(bbox.dy), 2),
                    "dz": round(float(bbox.dz), 2),
                },
                "holes_count": len(body.holes),
                "pockets_count": len(body.pockets),
                "is_rotationally_symmetric": bool(body.is_rotationally_symmetric),
                "is_sheet_metal": bool(body.sheet_metal.is_sheet_metal),
            },
            "attached_images": image_desc,
            "pdf_page_text_hints": page_text_hints,
        }
        questions = {
            "matched_page": {
                "type": "choice",
                "instructions": (
                    f"Compare Image 1 (3D CAD render of '{body.name}') and its dimensions/features in state "
                    f"against the attached PDF drawing pages (Image 2..Image {len(ordered_images)}). "
                    f"Check part title blocks, part names, shape silhouette, hole counts, and overall dimensions "
                    f"to pick the single PDF page that belongs to '{body.name}'."
                ),
                "criteria": criteria,
            }
        }
        return state, questions, ordered_images, choice_map

    def _resolve_multipage_pdf_sync(
        self,
        body: BodyFeatures,
        rfq: RfqBundle,
        *,
        assembly: AssemblyAnalysis | None = None,
        multiview_image_path: str | Path | None = None,
    ) -> tuple[int | None, str | None]:
        if not rfq.pdf_page_images:
            return None, None
        page_num, page_path = _match_pdf_page_by_text(body, rfq, assembly=assembly)
        if page_num is not None and page_path is not None:
            return page_num, page_path
        if len(rfq.pdf_page_images) <= 1:
            return page_num, page_path

        cad_img, _ = _select_images_for_body(
            body, rfq, assembly=assembly, multiview_image_path=multiview_image_path, drawing_image_paths=[]
        )
        state, questions, ordered_images, choice_map = self._build_pdf_page_match_request(
            body, rfq, cad_img
        )
        if not choice_map:
            return None, None
        try:
            data, _ = self.evaluate_raw(state=state, questions=questions, images=ordered_images)
            chosen = str(((data.get("answers") or {}).get("matched_page") or {}).get("choice") or "")
            if chosen in choice_map:
                return choice_map[chosen]
        except Exception:
            pass
        return None, None

    async def _resolve_multipage_pdf_async(
        self,
        body: BodyFeatures,
        rfq: RfqBundle,
        *,
        assembly: AssemblyAnalysis | None = None,
        multiview_image_path: str | Path | None = None,
    ) -> tuple[int | None, str | None]:
        if not rfq.pdf_page_images:
            return None, None
        page_num, page_path = _match_pdf_page_by_text(body, rfq, assembly=assembly)
        if page_num is not None and page_path is not None:
            return page_num, page_path
        if len(rfq.pdf_page_images) <= 1:
            return page_num, page_path

        cad_img, _ = _select_images_for_body(
            body, rfq, assembly=assembly, multiview_image_path=multiview_image_path, drawing_image_paths=[]
        )
        state, questions, ordered_images, choice_map = self._build_pdf_page_match_request(
            body, rfq, cad_img
        )
        if not choice_map:
            return None, None
        try:
            data, _ = await self.aevaluate_raw(state=state, questions=questions, images=ordered_images)
            chosen = str(((data.get("answers") or {}).get("matched_page") or {}).get("choice") or "")
            if chosen in choice_map:
                return choice_map[chosen]
        except Exception:
            pass
        return None, None

    def _prepare_body_request(
        self,
        body: BodyFeatures,
        rfq: RfqBundle,
        *,
        assembly: AssemblyAnalysis | None = None,
        multiview_image_path: str | Path | None = None,
        drawing_image_paths: Sequence[str | Path] | None = None,
        matched_drawing_page: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[str], str | None, str | None]:
        cad_img, drawing_imgs = _select_images_for_body(
            body,
            rfq,
            assembly=assembly,
            multiview_image_path=multiview_image_path,
            drawing_image_paths=drawing_image_paths,
            max_images=self.drex_config.max_images,
        )

        ordered_images: list[str] = []
        image_desc: dict[str, str] = {}
        if cad_img:
            ordered_images.append(cad_img)
            image_desc["Image 1"] = f"3D CAD multi-view render of {body.name}"
        for idx, dpath in enumerate(drawing_imgs):
            ordered_images.append(dpath)
            img_label = f"Image {len(ordered_images)}"
            if idx == 0 and matched_drawing_page is not None:
                image_desc[img_label] = (
                    f"2D engineering drawing (PDF Page {matched_drawing_page}: {Path(dpath).name})"
                )
            else:
                image_desc[img_label] = f"2D engineering drawing ({Path(dpath).name})"

        state = build_part_state(
            body,
            rfq,
            assembly=assembly,
            attached_image_descriptions=image_desc,
            matched_drawing_page=matched_drawing_page,
            max_state_tokens=self.drex_config.max_state_tokens,
        )
        questions = build_drex_questions(
            body.name,
            has_cad_multiview=bool(cad_img),
            has_drawing=bool(drawing_imgs),
        )
        primary_drawing = drawing_imgs[0] if drawing_imgs else None
        return state, questions, ordered_images, cad_img, primary_drawing

    def _parse_body_decision(
        self,
        *,
        body: BodyFeatures,
        questions: dict[str, dict[str, Any]],
        response_data: dict[str, Any],
        telemetry: DrexTelemetry,
        image_1_path: str | None,
        image_2_path: str | None,
        rfq: RfqBundle | None = None,
        matched_drawing_page: int | None = None,
    ) -> DrexBodyDecision:
        answers = response_data.get("answers") or {}
        q_results: list[DrexQuestionResult] = []

        for qid, qdef in questions.items():
            ans = answers.get(qid)
            if not isinstance(ans, dict):
                continue
            qtype = ans.get("type") or qdef.get("type")
            instr = str(qdef.get("instructions") or qid)
            if qtype == "noul":
                prob = float(ans.get("noul", 0.0))
                conf = float(ans.get("confidence", max(prob, 1.0 - prob)))
                verdict = "yes" if prob >= 0.5 else "no"
                q_results.append(
                    DrexQuestionResult(
                        question_id=qid,
                        question=instr,
                        criterion=qid,
                        verdict=verdict,
                        answer=verdict,
                        probability=round(max(0.0, min(1.0, prob)), 6),
                        confidence=round(max(0.0, min(1.0, conf)), 6),
                        raw_response=ans,
                        rationale=f"Calibrated P(yes)={prob:.4f}, confidence={conf:.4f}",
                        telemetry=telemetry,
                    )
                )
            elif qtype == "choice":
                chosen = str(ans.get("choice") or "")
                probs = {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()}
                top_prob = probs.get(chosen, float(ans.get("confidence", 0.0)))
                conf = float(ans.get("confidence", top_prob))
                q_results.append(
                    DrexQuestionResult(
                        question_id=qid,
                        question=instr,
                        criterion=qid,
                        verdict=chosen,
                        answer=chosen,
                        probability=round(max(0.0, min(1.0, top_prob)), 6),
                        confidence=round(max(0.0, min(1.0, conf)), 6),
                        raw_response=ans,
                        rationale=f"Selected '{chosen}' (p={top_prob:.4f}, conf={conf:.4f})",
                        telemetry=telemetry,
                    )
                )
            elif qtype == "score":
                score_val = float(ans.get("score", 0.0))
                conf = float(ans.get("confidence", 0.0))
                score_map = _score_probabilities_map(ans)
                top_label = max(score_map, key=score_map.get) if score_map else ""
                top_prob = score_map.get(top_label, conf)
                max_idx = max(1, len(score_map) - 1) if score_map else 4
                q_results.append(
                    DrexQuestionResult(
                        question_id=qid,
                        question=instr,
                        criterion=qid,
                        verdict=top_label or f"{score_val:.2f}",
                        answer=f"{score_val:.2f} / {max_idx}",
                        probability=round(max(0.0, min(1.0, top_prob)), 6),
                        confidence=round(max(0.0, min(1.0, conf)), 6),
                        raw_response=ans,
                        rationale=f"Expected score={score_val:.3f}/{max_idx}, top='{top_label}'",
                        telemetry=telemetry,
                    )
                )

        proc_ans = answers.get("process") or {}
        mat_ans = answers.get("material") or {}
        fin_ans = answers.get("surface_finish") or {}
        risk_ans = answers.get("manufacturability_risk") or {}
        tol_ans = answers.get("tolerance_tier") or {}
        cat_ans = answers.get("part_category") or {}

        proc_probs = {str(k): round(float(v), 6) for k, v in (proc_ans.get("probabilities") or {}).items()}
        mat_probs = {str(k): round(float(v), 6) for k, v in (mat_ans.get("probabilities") or {}).items()}
        fin_probs = {str(k): round(float(v), 6) for k, v in (fin_ans.get("probabilities") or {}).items()}
        risk_probs = _score_probabilities_map(risk_ans) if risk_ans else {}
        tol_probs = _score_probabilities_map(tol_ans) if tol_ans else {}

        rec_process = str(proc_ans.get("choice") or "")
        if not rec_process and proc_probs:
            rec_process = max(proc_probs, key=proc_probs.get)
        rec_material = mat_ans.get("choice")
        if not rec_material and mat_probs:
            rec_material = max(mat_probs, key=mat_probs.get)
        rec_finish = fin_ans.get("choice")
        if not rec_finish and fin_probs:
            rec_finish = max(fin_probs, key=fin_probs.get)

        rec_category = str(cat_ans.get("choice") or "").strip()
        if not rec_category:
            cat_probs = {str(k): float(v) for k, v in (cat_ans.get("probabilities") or {}).items()}
            rec_category = max(cat_probs, key=cat_probs.get) if cat_probs else "custom_machined"

        risk_score = float(risk_ans.get("score", 0.0)) if risk_ans else 0.0
        dfm_risk_prob = round(max(0.0, min(1.0, risk_score / 4.0)), 6)

        noul_probs = {
            qid: float((answers.get(qid) or {}).get("noul", 0.0))
            for qid in NOUL_QUESTION_IDS
        }
        cots_prob = round(max(0.0, min(1.0, noul_probs.get("cots_hardware", 0.0))), 6)

        matched_page_text = (
            rfq.pdf_page_texts.get(matched_drawing_page, "")
            if (rfq is not None and matched_drawing_page is not None)
            else ""
        )

        drawing_callouts: list[str] = []
        tolerances_detected: list[str] = []
        thread_callouts: list[str] = []
        ra_um: float | None = None
        dfm_flags: list[str] = []
        ambiguities: list[str] = []

        if noul_probs["has_image_tight_tolerance"] >= 0.65:
            tol_val_choice = str((answers.get("tight_tolerance_value") or {}).get("choice") or "").strip().lower()
            detected_tol_mm = _TOLERANCE_CHOICE_TO_MM.get(tol_val_choice)
            if detected_tol_mm is None:
                detected_tol_mm = _extract_tight_tolerance_mm_from_text(matched_page_text)
            if detected_tol_mm is None:
                detected_tol_mm = 0.015
            tol_label = f"±{detected_tol_mm:.3f}mm"
            tolerances_detected.append(tol_label)
            drawing_callouts.append(
                f"Tight tolerance callout {tol_label} detected (p={noul_probs['has_image_tight_tolerance']:.2f})"
            )
        if noul_probs["has_thread_or_tap_callout"] >= 0.65:
            hole_threads = [h.thread_callout for h in body.holes if h.thread_callout]
            thread_ans = answers.get("thread_spec") or {}
            thread_choice = str(thread_ans.get("choice") or "").strip().lower()
            thread_probs = {
                str(k).strip().lower(): float(v)
                for k, v in (thread_ans.get("probabilities") or {}).items()
            }
            extracted_specs: list[str] = []
            if thread_choice in _THREAD_SPEC_TO_CALLOUT:
                extracted_specs.append(_THREAD_SPEC_TO_CALLOUT[thread_choice])
            for spec_key, prob in sorted(
                ((k, v) for k, v in thread_probs.items() if k in _THREAD_SPEC_TO_CALLOUT and v >= 0.25),
                key=lambda item: item[1],
                reverse=True,
            ):
                tag = _THREAD_SPEC_TO_CALLOUT[spec_key]
                if tag not in extracted_specs:
                    extracted_specs.append(tag)

            if hole_threads:
                thread_callouts = list(dict.fromkeys(hole_threads))
            elif extracted_specs:
                thread_callouts = extracted_specs
            elif matched_page_text:
                thread_callouts = extract_thread_callouts_from_text(matched_page_text)
            elif rfq is not None:
                thread_callouts = extract_thread_callouts_from_text(rfq.raw_email_text or "")

            if thread_callouts:
                described = ", ".join(_describe_thread_callout(c, body) for c in thread_callouts)
                drawing_callouts.append(
                    f"Thread/tap callout detected ({described}, p={noul_probs['has_thread_or_tap_callout']:.2f})"
                )
            else:
                drawing_callouts.append(
                    f"Thread/tap callout detected (spec unspecified, p={noul_probs['has_thread_or_tap_callout']:.2f})"
                )
        if noul_probs["has_surface_roughness_callout"] >= 0.65:
            ra_choice = str((answers.get("roughness_ra_value") or {}).get("choice") or "").strip().lower()
            ra_um = _RA_CHOICE_TO_UM.get(ra_choice)
            if ra_um is None:
                ra_um = _extract_ra_um_from_text(matched_page_text)
            if ra_um is None:
                ra_um = 0.8
            drawing_callouts.append(
                f"Surface roughness Ra {ra_um:g} µm detected (p={noul_probs['has_surface_roughness_callout']:.2f})"
            )
        if noul_probs["has_deep_narrow_pocket_risk"] >= 0.65:
            dfm_flags.append(
                f"Deep/narrow pocket risk flagged by Drex (p={noul_probs['has_deep_narrow_pocket_risk']:.2f})"
            )
        if noul_probs["has_conflicting_rfq_requirements"] >= 0.65:
            ambiguities.append(
                f"Conflicting/ambiguous RFQ requirements (p={noul_probs['has_conflicting_rfq_requirements']:.2f})"
            )
        if noul_probs["requires_human_dfm_escalation"] >= 0.65:
            dfm_flags.append(
                f"Human DFM escalation recommended (p={noul_probs['requires_human_dfm_escalation']:.2f})"
            )

        return DrexBodyDecision(
            body_id=body.body_id,
            body_name=body.name,
            process_probabilities=proc_probs,
            material_probabilities=mat_probs,
            finish_probabilities=fin_probs,
            tolerance_probabilities=tol_probs,
            risk_probabilities=risk_probs,
            recommended_process=rec_process,
            inferred_material=str(rec_material) if rec_material else None,
            inferred_finish=str(rec_finish) if rec_finish else None,
            drawing_callouts=drawing_callouts,
            tolerances_detected=tolerances_detected,
            thread_callouts=thread_callouts,
            surface_finish_ra_um=ra_um,
            dfm_risk_probability=dfm_risk_prob,
            dfm_flags=dfm_flags,
            ambiguities=ambiguities,
            image_1_cad_multiview_path=image_1_path,
            image_2_drawing_path=image_2_path,
            questions=q_results,
            total_tokens=telemetry.total_tokens,
            total_cost_usd=telemetry.estimated_cost_usd,
            total_latency_ms=telemetry.latency_ms,
            part_category=rec_category,
            cots_probability=cots_prob,
            matched_drawing_page=matched_drawing_page,
            drex_model_used=telemetry.model,
        )

    def evaluate_body(
        self,
        body: BodyFeatures,
        rfq: RfqBundle,
        *,
        assembly: AssemblyAnalysis | None = None,
        multiview_image_path: str | Path | None = None,
        drawing_image_paths: Sequence[str | Path] | None = None,
    ) -> DrexBodyDecision:
        """Synchronously evaluate one CAD body + RFQ + images via Drex Max."""
        matched_page: int | None = None
        effective_drawings = drawing_image_paths
        if drawing_image_paths is None and rfq.pdf_page_images:
            if len(rfq.pdf_page_images) > 1:
                matched_page, matched_png = self._resolve_multipage_pdf_sync(
                    body,
                    rfq,
                    assembly=assembly,
                    multiview_image_path=multiview_image_path,
                )
                if matched_png:
                    effective_drawings = [matched_png]
            else:
                only_page, only_png = next(iter(sorted(rfq.pdf_page_images.items())))
                if only_png and Path(only_png).is_file():
                    matched_page = only_page

        state, questions, ordered_images, img1, img2 = self._prepare_body_request(
            body,
            rfq,
            assembly=assembly,
            multiview_image_path=multiview_image_path,
            drawing_image_paths=effective_drawings,
            matched_drawing_page=matched_page,
        )
        data, telemetry = self.evaluate_raw(
            state=state,
            questions=questions,
            images=ordered_images,
        )
        return self._parse_body_decision(
            body=body,
            questions=questions,
            response_data=data,
            telemetry=telemetry,
            image_1_path=img1,
            image_2_path=img2,
            rfq=rfq,
            matched_drawing_page=matched_page,
        )

    async def aevaluate_body(
        self,
        body: BodyFeatures,
        rfq: RfqBundle,
        *,
        assembly: AssemblyAnalysis | None = None,
        multiview_image_path: str | Path | None = None,
        drawing_image_paths: Sequence[str | Path] | None = None,
    ) -> DrexBodyDecision:
        """Asynchronously evaluate one CAD body + RFQ + images via Drex Max."""
        matched_page: int | None = None
        effective_drawings = drawing_image_paths
        if drawing_image_paths is None and rfq.pdf_page_images:
            if len(rfq.pdf_page_images) > 1:
                matched_page, matched_png = await self._resolve_multipage_pdf_async(
                    body,
                    rfq,
                    assembly=assembly,
                    multiview_image_path=multiview_image_path,
                )
                if matched_png:
                    effective_drawings = [matched_png]
            else:
                only_page, only_png = next(iter(sorted(rfq.pdf_page_images.items())))
                if only_png and Path(only_png).is_file():
                    matched_page = only_page

        state, questions, ordered_images, img1, img2 = self._prepare_body_request(
            body,
            rfq,
            assembly=assembly,
            multiview_image_path=multiview_image_path,
            drawing_image_paths=effective_drawings,
            matched_drawing_page=matched_page,
        )
        data, telemetry = await self.aevaluate_raw(
            state=state,
            questions=questions,
            images=ordered_images,
        )
        return self._parse_body_decision(
            body=body,
            questions=questions,
            response_data=data,
            telemetry=telemetry,
            image_1_path=img1,
            image_2_path=img2,
            rfq=rfq,
            matched_drawing_page=matched_page,
        )

    async def aevaluate_assembly(
        self,
        assembly: AssemblyAnalysis,
        rfq: RfqBundle,
        *,
        max_concurrency: int = 4,
    ) -> list[DrexBodyDecision]:
        """Concurrently evaluate all bodies in an assembly with bounded concurrency."""
        sem = asyncio.Semaphore(max(1, int(max_concurrency)))

        async def _run_one(b: BodyFeatures) -> DrexBodyDecision:
            async with sem:
                return await self.aevaluate_body(b, rfq, assembly=assembly)

        return list(await asyncio.gather(*(_run_one(b) for b in assembly.bodies)))

    def offline_fallback(
        self,
        body: BodyFeatures,
        rfq: RfqBundle,
    ) -> DrexBodyDecision:
        """Deterministic offline fallback when Drex API is disabled or unavailable."""
        hints_text = " ".join(rfq.material_hints or []) + "\n" + (rfq.raw_email_text or "")
        low = hints_text.lower()
        mat_key = "al_6061"
        if re.search(r"\b(?:al\s*)?5052\b", low):
            mat_key = "al_5052"
        elif re.search(r"\b(?:al\s*)?7075\b", low):
            mat_key = "al_7075"
        elif re.search(r"\b(?:ss\s*)?304\b", low):
            mat_key = "ss_304"
        elif re.search(r"\b(?:ss\s*)?316\b", low):
            mat_key = "ss_316"
        elif re.search(r"\b1018\b", low):
            mat_key = "mild_steel_1018"
        elif re.search(r"\b360\b|brass", low):
            mat_key = "brass_360"
        elif "delrin" in low or "acetal" in low or "pom" in low:
            mat_key = "delrin_pom"

        cots_hints_joined = " ".join(body.cots_signature_hints or []).lower()
        part_cat = "custom_machined"
        cots_prob = 0.0
        if cots_hints_joined:
            cots_prob = 0.95
            if "rivet" in cots_hints_joined:
                part_cat = "cots_fastener_or_pin"
            elif "bearing" in cots_hints_joined or "race" in cots_hints_joined:
                part_cat = "cots_bearing_or_ball"
            elif "washer" in cots_hints_joined or "seal" in cots_hints_joined:
                part_cat = "cots_seal_or_ring"
            else:
                part_cat = "cots_fastener_or_pin"

        from zerocam.decision.policy import (
            _RFQ_3PLUS2_RE,
            _body_needs_auto_3plus2,
            _effective_max_depth_to_radius,
        )

        wants_3plus2 = bool(_RFQ_3PLUS2_RE.search(rfq.raw_email_text or ""))
        true_undercuts = [u for u in (body.undercuts or []) if not getattr(u, "is_reachable_3plus2", False)]
        has_true_int_uc = bool(getattr(body, "has_true_internal_undercut", False))
        max_dr = _effective_max_depth_to_radius(body)
        has_reachable_angled = bool(body.undercuts) and not true_undercuts and not has_true_int_uc

        if true_undercuts or has_true_int_uc or (max_dr is not None and max_dr >= 10.0):
            proc_key = "unmachinable_requires_5axis_or_edm"
            if not cots_hints_joined:
                part_cat = "custom_unmachinable"
        elif wants_3plus2:
            proc_key = "3plus2_indexed_5axis"
        elif has_reachable_angled or _body_needs_auto_3plus2(body):
            proc_key = "3plus2_indexed_5axis"
        elif body.sheet_metal.is_sheet_metal:
            proc_key = "laser_sheet_metal"
        elif body.is_rotationally_symmetric and body.rotational_symmetry_score >= 0.85:
            proc_key = "cnc_2axis_lathe"
        else:
            proc_key = "cnc_3axis_mill"

        matched_page, matched_png = _match_pdf_page_by_text(body, rfq)
        img2 = matched_png or (rfq.drawing_png_files[0] if rfq.drawing_png_files else None)
        thread_callouts = extract_thread_callouts_from_text(
            (rfq.pdf_page_texts.get(matched_page, "") if matched_page else "")
            + "\n"
            + (rfq.raw_email_text or "")
        )
        return DrexBodyDecision(
            body_id=body.body_id,
            body_name=body.name,
            process_probabilities={proc_key: 0.95},
            material_probabilities={mat_key: 0.90},
            finish_probabilities={"as_machined": 0.85},
            recommended_process=proc_key,
            inferred_material=mat_key,
            inferred_finish="as_machined",
            thread_callouts=thread_callouts,
            image_1_cad_multiview_path=body.multiview_png_path or body.render_views.get("multiview"),
            image_2_drawing_path=img2,
            part_category=part_cat,
            cots_probability=cots_prob,
            matched_drawing_page=matched_page,
            drex_model_used="offline_fallback",
        )

    def evaluate_assembly(
        self,
        assembly: AssemblyAnalysis,
        rfq: RfqBundle,
        *,
        max_concurrency: int = 4,
    ) -> list[DrexBodyDecision]:
        """Synchronously evaluate all bodies in an assembly (runs async batch if no loop)."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.aevaluate_assembly(assembly, rfq, max_concurrency=max_concurrency)
            )
        return [self.evaluate_body(b, rfq, assembly=assembly) for b in assembly.bodies]
