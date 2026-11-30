"""Per-feature binding of drawing callouts (tight tolerance, thread, Ra) to specific B-Rep features.

The part-level Drex questions say *whether* a drawing has a tight tolerance, a thread or an Ra callout.
This module asks *which feature* each callout belongs to, so the CAM reams one bore instead of every hole
and skims only the faces the drawing names. Measured on 6 drawings (out/r5/REPORT.md): 23/23 callout sets
exact vs 18/23 for the part-level rule.

Division of work:
  * code lists the candidate features (holes and planar faces, in the machining frame) in plain words;
  * Drex answers one Noul per hole per active property (tapped, tight). Holes are judged one at a time;
  * for Ra, Drex picks the face from all faces at once (a Choice with a "none" option), then is asked again
    with the chosen faces removed until it answers "none". One Noul per face did not work (O-ring floor 0.13);
  * code checks every answer (a tapped hole must be at a tap-drill or major diameter of a called-out thread)
    and maps each Ra face to an operation (top facing, bottom facing, a pocket floor).

Binding only narrows a part-level callout when every answer is decisive and every bound feature maps to an
operation. Anything else leaves that property part-level (today's behaviour), so a part never gets less
finishing than before.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from zerocam.models import AssemblyAnalysis, BodyFeatures, FeatureBinding, HoleFeature, PartPolicyDecision

log = logging.getLogger(__name__)

DECISIVE_YES = 0.75
DECISIVE_NO = 0.25
RA_MIN_TOP_PROBABILITY = 0.70
RA_MAX_ROUNDS = 4
MIN_FACE_AREA_MM2 = 30.0
FACE_Z_TOL_MM = 0.25
BINDABLE_PROCESSES = {"cnc_3axis_mill", "3_axis_mill"}

DRAWING_NOTE = "Image 1 (attached) is the customer's engineering drawing for this part."
_THREAD_RE = re.compile(r"M\s*(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)")


class _RawClient(Protocol):
    def evaluate_raw(
        self, *, state: Any, questions: dict[str, dict[str, Any]], images: Sequence[str | Path] | None = None
    ) -> tuple[dict[str, Any], Any]: ...


# ---------------------------------------------------------------------------
# Candidates (machining frame = the analyzer's MCS: centred in XY, Z from the bottom to the top of the part)
# ---------------------------------------------------------------------------


def _side_label(v: Sequence[float]) -> str:
    a = np.asarray(v, dtype=float)
    a = a / max(1e-9, float(np.linalg.norm(a)))
    for lbl, ax in (
        ("+Z (top)", (0, 0, 1)),
        ("-Z (bottom)", (0, 0, -1)),
        ("+X", (1, 0, 0)),
        ("-X", (-1, 0, 0)),
        ("+Y", (0, 1, 0)),
        ("-Y", (0, -1, 0)),
    ):
        if float(a @ np.asarray(ax, dtype=float)) > 0.97:
            return lbl
    return f"angled ({a[0]:.2f},{a[1]:.2f},{a[2]:.2f})"


def _bounds(body: BodyFeatures) -> tuple[float, float, float, float, float, float]:
    b = body.mcs_bbox or body.bbox
    return b.x_min, b.y_min, b.z_min, b.x_max, b.y_max, b.z_max


def hole_candidates(body: BodyFeatures) -> list[dict[str, Any]]:
    """Describe every hole of the body; ids are H1..Hn in body.holes order."""
    xmin, ymin, _zmin, xmax, ymax, _zmax = _bounds(body)
    out: list[dict[str, Any]] = []
    for i, h in enumerate(body.holes):
        inward = np.asarray(h.axis_direction, dtype=float)
        sib = sum(
            1
            for g in body.holes
            if abs(g.diameter_mm - h.diameter_mm) < 0.05
            and float(np.dot(np.asarray(g.axis_direction, dtype=float), inward)) > 0.99
        )
        c = np.asarray(h.center, dtype=float)
        out.append(
            {
                "id": f"H{i + 1}",
                "kind": "hole",
                "diameter_mm": round(h.diameter_mm, 2),
                "depth_mm": round(h.depth_mm, 1),
                "through": bool(h.is_through),
                "opens_toward": _side_label(-inward),
                "note": "full round hole",
                "counterbore_diameter_mm": round(h.counterbore_diameter_mm, 2) if h.counterbore_diameter_mm else None,
                "identical_siblings": sib,
                "position": {
                    "x_frac": round((c[0] - xmin) / max(1e-6, xmax - xmin), 2),
                    "y_frac": round((c[1] - ymin) / max(1e-6, ymax - ymin), 2),
                },
            }
        )
    return out


def face_candidates(body: BodyFeatures) -> list[dict[str, Any]]:
    """Describe planar faces >= 30 mm2 in drawing language; ids are F1..Fn by decreasing area."""
    xmin, ymin, zmin, xmax, ymax, zmax = _bounds(body)
    names = {"+X": "right side wall (+X)", "-X": "left side wall (-X)", "+Y": "back side wall (+Y)", "-Y": "front side wall (-Y)"}
    out: list[dict[str, Any]] = []
    faces = sorted((f for f in body.planar_faces if f.area_mm2 >= MIN_FACE_AREA_MM2), key=lambda f: -f.area_mm2)
    for j, f in enumerate(faces, start=1):
        z = float(f.center[2])
        lbl = _side_label(f.normal)
        wb = f.outer_wire_bbox
        ext = (wb.dx, wb.dy, wb.dz) if wb is not None else (0.0, 0.0, 0.0)
        if lbl.startswith("+Z") and z >= zmax - 0.2:
            desc = f"top outer face of the part (faces up, at the full height {zmax - zmin:.1f} mm)"
        elif lbl.startswith("-Z") and z <= zmin + 0.2:
            desc = "bottom outer face of the part (faces down, the face the part sits on)"
        elif lbl.startswith("+Z"):
            desc = (
                f"floor of a pocket or recess that opens on the TOP side: about {ext[0]:.0f} x {ext[1]:.0f} mm, "
                f"{zmax - z:.1f} mm below the top face"
            )
        elif lbl.startswith("-Z"):
            desc = (
                f"floor of a pocket or recess that opens on the BOTTOM side: about {ext[0]:.0f} x {ext[1]:.0f} mm, "
                f"{z - zmin:.1f} mm above the bottom face"
            )
        elif lbl in names:
            if "X" in lbl:
                outer = abs(float(f.center[0]) - (xmax if lbl == "+X" else xmin)) < 0.3
            else:
                outer = abs(float(f.center[1]) - (ymax if lbl == "+Y" else ymin)) < 0.3
            desc = names[lbl] + (
                " of the outer outline" if outer else f" inside a pocket or step, about {max(ext):.0f} mm long and {ext[2]:.1f} mm tall"
            )
        else:
            desc = f"angled flat face (normal {lbl})"
        out.append({"id": f"F{j}", "kind": "planar_face", "description": desc, "area_mm2": round(f.area_mm2), "_face": f})
    return out


# ---------------------------------------------------------------------------
# Questions (wording kept from the measured experiment, out/r5/drex_binding.py and drex_ra_loop.py)
# ---------------------------------------------------------------------------


def _hole_questions(holes: list[dict[str, Any]], *, ask_tapped: bool, ask_tight: bool) -> dict[str, dict[str, Any]]:
    q: dict[str, dict[str, Any]] = {}
    for i, h in enumerate(holes):
        ref = f"`features[{i}]`"
        if ask_tapped:
            q[f"{h['id']}__tapped"] = {
                "type": "noul",
                "instructions": (
                    f"{DRAWING_NOTE} Using that drawing, decide whether the hole described in {ref} is a tapped "
                    f"(threaded) hole: does a thread or tap callout on the drawing (for example 'M6x1.0-6H TAP') apply "
                    f"to this particular hole? Match the callout to the hole by count, the side it opens to, depth and "
                    f"position. A tapped hole is modelled at its tap-drill diameter, which is smaller than the thread "
                    f"size (an M6 thread is drilled at about 5.0 mm, M8 at about 6.8 mm). Pocket corner radii "
                    f"(partial arcs) and plain clearance or dowel holes are not tapped."
                ),
            }
        if ask_tight:
            q[f"{h['id']}__tight"] = {
                "type": "noul",
                "instructions": (
                    f"{DRAWING_NOTE} Using that drawing, decide whether the drawing gives the hole described in {ref} "
                    f"its own tolerance tighter than the general tolerance: a +/- value of 0.02 mm or smaller "
                    f"(for example +/- 0.010 mm or +/- 0.015 mm) or a fit class such as H7. Answer no if this hole is "
                    f"covered only by the general tolerance (for example ISO 2768-m) or if the tight callout belongs "
                    f"to a different hole. Match by diameter, count, the side it opens to and position."
                ),
            }
    return q


def _ra_round_question(faces: list[dict[str, Any]], already: list[dict[str, Any]], ra_um: float) -> dict[str, Any]:
    crit = {f["id"]: f["description"] for f in faces}
    if already:
        picked = "; ".join(f"{f['id']}: {f['description']}" for f in already)
        crit["none"] = "The roughness callout names no other flat face than the ones already found."
        lead = (
            f"{DRAWING_NOTE} The drawing's surface roughness callout of Ra {ra_um:g} micrometres (or finer) has already "
            f"been matched to these faces: {picked}. Does the callout also name another flat face? If yes, which one?"
        )
    else:
        crit["none"] = f"The drawing has no surface roughness callout of Ra {ra_um:g} micrometres or finer for any face."
        lead = (
            f"{DRAWING_NOTE} Find the surface roughness callout on that drawing that requires Ra {ra_um:g} "
            f"micrometres or finer, if there is one. Which flat face of the part does it apply to? If the callout "
            f"names more than one face, pick the one it names first."
        )
    return {
        "type": "choice",
        "instructions": (
            f"{lead} Compare the drawing's wording and the view it points into (for example 'top face', 'pocket "
            f"floor', 'O-ring recess', a section view) with each face's description."
        ),
        "criteria": crit,
    }


def _state(body: BodyFeatures, features: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    xmin, ymin, zmin, xmax, ymax, zmax = _bounds(body)
    st: dict[str, Any] = {
        "part": {
            "name": body.name,
            "envelope_mm": [round(xmax - xmin, 1), round(ymax - ymin, 1), round(zmax - zmin, 1)],
            "units": "mm",
            "frame_note": (
                "Feature directions are in the part's machining frame (+Z up as clamped for the first operation). "
                "This usually matches the drawing's top view; if the drawing shows the part from another side, match "
                "by diameter, count and position."
            ),
        },
        "drawing": DRAWING_NOTE,
        "attached_images": {"Image 1": "customer engineering drawing (2D views, callouts, title block)"},
    }
    if features is not None:
        st["features"] = features
    return st


def _noul(ans: Any) -> float | None:
    if not isinstance(ans, dict):
        return None
    v = ans.get("noul", ans.get("probability"))
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if 0.0 <= f <= 1.0 else None


# ---------------------------------------------------------------------------
# Code checks and mapping
# ---------------------------------------------------------------------------


def _thread_specs(labels: Sequence[str]) -> list[tuple[str, float, float]]:
    specs: list[tuple[str, float, float]] = []
    for lbl in labels or []:
        m = _THREAD_RE.search(str(lbl))
        if m:
            specs.append((str(lbl), float(m.group(1)), float(m.group(2))))
    return specs


def _thread_for_hole(hole: HoleFeature, specs: list[tuple[str, float, float]]) -> str | None:
    """The called-out thread whose tap drill (or modelled major diameter) fits this hole, else None."""
    best: tuple[float, str] | None = None
    for lbl, major, pitch in specs:
        err = min(abs(hole.diameter_mm - (major - pitch)) / 0.40, abs(hole.diameter_mm - major) / 0.10)
        if err <= 1.0 and (best is None or err < best[0]):
            best = (err, lbl)
    return best[1] if best else None


def _map_ra_face(body: BodyFeatures, face: Any) -> tuple[str, str | None]:
    """Map a planar face to the operation that finishes it: ('top'|'bottom'|'pocket', pocket_id) or ('unmapped', None)."""
    _xmin, _ymin, zmin, _xmax, _ymax, zmax = _bounds(body)
    lbl = _side_label(face.normal)
    z = float(face.center[2])
    if lbl.startswith("+Z") and abs(z - zmax) <= FACE_Z_TOL_MM:
        return "top", None
    if lbl.startswith("-Z") and abs(z - zmin) <= FACE_Z_TOL_MM:
        return "bottom", None
    if lbl.startswith("+Z") or lbl.startswith("-Z"):
        from_bottom = lbl.startswith("-Z")
        cx, cy = float(face.center[0]), float(face.center[1])
        best: tuple[float, str] | None = None
        for p in body.pockets:
            opens_bottom = "-Z" in (p.accessible_from or []) or abs(float(p.z_bottom) - zmin) <= FACE_Z_TOL_MM
            if from_bottom:
                # A pocket opening on the bottom keeps its floor at z_top (it is cut upward from the bottom face).
                if not opens_bottom or abs(float(p.z_top) - z) > FACE_Z_TOL_MM:
                    continue
            elif abs(float(p.z_bottom) - z) > FACE_Z_TOL_MM:
                continue
            half = 0.5 * max(p.width_mm, p.length_mm) + 0.5
            d = float(np.hypot(cx - float(p.center[0]), cy - float(p.center[1])))
            if d <= half and (best is None or d < best[0]):
                best = (d, p.pocket_id)
        if best is not None and best[1]:
            return "pocket", best[1]
    return "unmapped", None


# ---------------------------------------------------------------------------
# Drex calls
# ---------------------------------------------------------------------------


def _bind_holes(client: _RawClient, body: BodyFeatures, decision: PartPolicyDecision, image: str, fb: FeatureBinding) -> None:
    ask_tapped = bool(decision.thread_tap_active and decision.thread_callouts)
    ask_tight = bool(decision.tight_tolerance_active)
    if not body.holes or not (ask_tapped or ask_tight):
        if decision.tight_tolerance_active and not body.holes:
            fb.fallbacks.append("tight: part has no holes; tolerance stays part-level")
        return
    holes = hole_candidates(body)
    resp, _tel = client.evaluate_raw(
        state=_state(body, holes), questions=_hole_questions(holes, ask_tapped=ask_tapped, ask_tight=ask_tight), images=[image]
    )
    answers = (resp or {}).get("answers") or {}
    fb.drex_model = str((resp or {}).get("model") or fb.drex_model)
    specs = _thread_specs(decision.thread_callouts)
    id_to_hole = {(body.holes[i].hole_id or h["id"]): body.holes[i] for i, h in enumerate(holes)}
    probs: dict[str, dict[str, float | None]] = {}
    for i, h in enumerate(holes):
        hid = body.holes[i].hole_id or h["id"]
        for prop, active in (("tapped", ask_tapped), ("tight", ask_tight)):
            if active:
                p = _noul(answers.get(f"{h['id']}__{prop}"))
                probs.setdefault(hid, {})[prop] = p
                fb.hole_probabilities.setdefault(hid, {})[prop] = round(p, 4) if p is not None else -1.0
    for prop, active in (("tapped", ask_tapped), ("tight", ask_tight)):
        if not active:
            continue
        bound: list[str] = []
        undecided: list[str] = []
        conf = 1.0
        for hid, pp in probs.items():
            p = pp.get(prop)
            if p is None or DECISIVE_NO < p < DECISIVE_YES:
                undecided.append(hid)
                continue
            conf = min(conf, max(p, 1.0 - p))
            if p >= DECISIVE_YES:
                bound.append(hid)
        if undecided:
            fb.fallbacks.append(f"{prop}: answers not decisive for {', '.join(undecided)}; callout stays part-level")
            continue
        if not bound:
            fb.fallbacks.append(f"{prop}: drawing callout matched no hole (may be on another feature); stays part-level")
            continue
        if prop == "tapped":
            misfit = [hid for hid in bound if _thread_for_hole(id_to_hole[hid], specs) is None]
            if misfit:
                fb.fallbacks.append(
                    f"tapped: {', '.join(misfit)} not at a tap-drill or major diameter of {', '.join(decision.thread_callouts)}; stays part-level"
                )
                continue
            fb.tapped_hole_ids = bound
        else:
            # A hole that fits the called-out thread and was not clearly judged "not tapped" may be a thread:
            # a precision bore there would destroy it. The answers conflict, so the tolerance stays part-level.
            maybe_thread = [
                hid
                for hid in bound
                if decision.thread_tap_active
                and _thread_for_hole(id_to_hole[hid], specs) is not None
                and (probs[hid].get("tapped") is None or probs[hid]["tapped"] > DECISIVE_NO)  # type: ignore[operator]
            ]
            if maybe_thread:
                fb.fallbacks.append(
                    f"tight: {', '.join(maybe_thread)} may be tapped ({', '.join(decision.thread_callouts)}); a bore "
                    f"there would cut the thread away, so the tolerance stays part-level"
                )
                continue
            fb.tight_hole_ids = bound
        fb.confidence = min(fb.confidence, conf)


def _bind_ra(client: _RawClient, body: BodyFeatures, decision: PartPolicyDecision, image: str, fb: FeatureBinding) -> None:
    if not decision.surface_roughness_active:
        return
    faces = face_candidates(body)
    if not faces:
        fb.fallbacks.append("ra: no planar faces to bind; roughness stays part-level")
        return
    ra_um = float(decision.surface_finish_ra_um or 0.8)
    chosen: list[dict[str, Any]] = []
    ra_conf = 1.0
    for rnd in range(RA_MAX_ROUNDS):
        remaining = [f for f in faces if f not in chosen]
        visible = [{k: v for k, v in f.items() if k != "_face"} for f in remaining]
        resp, _tel = client.evaluate_raw(
            state=_state(body), questions={"ra_face": _ra_round_question(visible, [{k: v for k, v in f.items() if k != "_face"} for f in chosen], ra_um)}, images=[image]
        )
        fb.drex_model = str((resp or {}).get("model") or fb.drex_model)
        a = ((resp or {}).get("answers") or {}).get("ra_face") or {}
        probs = {str(k): float(v) for k, v in (a.get("probabilities") or {}).items()}
        top = a.get("choice")
        p_top = probs.get(str(top), float(a.get("confidence") or 0.0))
        fb.ra_rounds.append({"round": rnd + 1, "choice": top, "p": round(p_top, 4)})
        if top == "none":
            if p_top < RA_MIN_TOP_PROBABILITY:
                fb.fallbacks.append(f"ra: round {rnd + 1} 'none' not decisive (p={p_top:.2f}); roughness stays part-level")
                return
            ra_conf = min(ra_conf, p_top)
            break
        if p_top < RA_MIN_TOP_PROBABILITY or top not in {f["id"] for f in remaining}:
            fb.fallbacks.append(f"ra: round {rnd + 1} choice {top!r} not decisive (p={p_top:.2f}); roughness stays part-level")
            return
        chosen.append(next(f for f in remaining if f["id"] == top))
        ra_conf = min(ra_conf, p_top)
    else:
        fb.fallbacks.append(f"ra: still finding faces after {RA_MAX_ROUNDS} rounds; roughness stays part-level")
        return
    if not chosen:
        fb.fallbacks.append("ra: drawing callout matched no flat face; roughness stays part-level")
        return
    top_face = bottom_face = False
    pockets: list[str] = []
    for f in chosen:
        kind, pid = _map_ra_face(body, f["_face"])
        if kind == "unmapped":
            fb.fallbacks.append(f"ra: face {f['id']} ({f['description']}) has no finishing operation; roughness stays part-level")
            return
        top_face |= kind == "top"
        bottom_face |= kind == "bottom"
        if pid and pid not in pockets:
            pockets.append(pid)
    fb.ra_face_indices = [int(f["_face"].face_index) for f in chosen]
    fb.confidence = min(fb.confidence, ra_conf)
    fb.ra_top_face, fb.ra_bottom_face, fb.ra_pocket_ids = top_face, bottom_face, pockets
    fb.notes.append("ra faces: " + "; ".join(f"{f['id']} {f['description']}" for f in chosen))


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def needs_binding(body: BodyFeatures, decision: PartPolicyDecision) -> bool:
    drex = decision.drex_decision
    image = drex.image_2_drawing_path if drex is not None else None
    return bool(
        decision.is_machinable
        and not decision.is_cots
        and decision.process in BINDABLE_PROCESSES
        and image
        and Path(image).is_file()
        and (decision.tight_tolerance_active or decision.surface_roughness_active or (decision.thread_tap_active and decision.thread_callouts))
    )


def bind_body_callouts(client: _RawClient, body: BodyFeatures, decision: PartPolicyDecision) -> FeatureBinding | None:
    """Ask Drex which features carry each active callout. None when the body needs no binding."""
    if not needs_binding(body, decision):
        return None
    image = str(decision.drex_decision.image_2_drawing_path)  # type: ignore[union-attr]
    fb = FeatureBinding()
    _bind_holes(client, body, decision, image, fb)
    _bind_ra(client, body, decision, image, fb)
    return fb


def apply_feature_binding(body: BodyFeatures, decision: PartPolicyDecision, fb: FeatureBinding) -> None:
    """Write the binding onto the holes (tolerance/thread callouts) and the decision (CAM + verifier read it)."""
    decision.feature_binding = fb
    by_id = {h.hole_id: h for h in body.holes if h.hole_id}
    parts: list[str] = []
    if fb.tight_hole_ids is not None:
        tol = decision.tightest_tolerance_mm or 0.015
        for hid in fb.tight_hole_ids:
            h = by_id.get(hid)
            if h is not None and not h.tolerance_callout:
                h.tolerance_callout = f"±{tol:.3f} mm (drawing callout, bound per feature)"
        dias = ", ".join(f"Ø{by_id[h].diameter_mm:g}" for h in fb.tight_hole_ids if h in by_id)
        parts.append(f"tight ±{tol:.3f} mm on {len(fb.tight_hole_ids)} hole(s) ({dias}); other holes general tolerance")
    if fb.tapped_hole_ids is not None:
        specs = _thread_specs(decision.thread_callouts)
        for hid in fb.tapped_hole_ids:
            h = by_id.get(hid)
            if h is not None and not h.thread_callout:
                h.thread_callout = _thread_for_hole(h, specs)
        parts.append(f"thread on {len(fb.tapped_hole_ids)} hole(s); other holes not tapped")
    if fb.ra_face_indices is not None:
        where = (["top face"] if fb.ra_top_face else []) + (["bottom face"] if fb.ra_bottom_face else []) + [
            f"pocket {p} floor" for p in fb.ra_pocket_ids
        ]
        parts.append(f"Ra {decision.surface_finish_ra_um or 0.8:g} µm on {', '.join(where)} only")
    if parts:
        decision.drawing_callouts_injected.append("Per-feature drawing binding (Drex): " + "; ".join(parts))
        if "DRAWING_CALLOUTS_BOUND_PER_FEATURE" not in decision.policy_rules_triggered:
            decision.policy_rules_triggered.append("DRAWING_CALLOUTS_BOUND_PER_FEATURE")


def bind_assembly_callouts(client: _RawClient, assembly: AssemblyAnalysis, decisions: list[PartPolicyDecision]) -> None:
    """Bind callouts for every body that needs it. A failed call leaves that body part-level and says so."""
    by_id = {b.body_id: b for b in assembly.bodies}
    for d in decisions:
        body = by_id.get(d.body_id)
        if body is None or not needs_binding(body, d):
            continue
        try:
            fb = bind_body_callouts(client, body, d)
        except Exception as exc:  # noqa: BLE001 - binding is an optimisation; part-level rule stays in force
            log.warning("feature binding failed for %s: %s", body.name, exc)
            if "FEATURE_BINDING_UNAVAILABLE" not in d.policy_rules_triggered:
                d.policy_rules_triggered.append("FEATURE_BINDING_UNAVAILABLE")
            d.drawing_callouts_injected.append(f"Per-feature binding unavailable ({type(exc).__name__}); callouts applied to the whole part")
            continue
        if fb is not None:
            apply_feature_binding(body, d, fb)
