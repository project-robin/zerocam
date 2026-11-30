> Evaluation report from development (R5/R6 rounds). Script paths under `out/` refer to local working files that are not in the repository.

# R5 report: completeness, lathe escalation, 266-part internet benchmark

Date: 2026-11-29. Plan and checklist: `out/r5/PLAN.md`. All runs were one job at a time under a 2.8 GB
systemd memory cap, with outputs on disk.

## Final gates (on the final code)
| Gate | Result |
|---|---|
| `sha256sum -c eval_3plus2/SHA256SUMS` | OK (nothing under `eval_3plus2/` changed) |
| Oracle self-test (8 bad programs + 1 good) | 8/8 caught, good program passes |
| Full pytest | 184 passed, 0 failed (45 min) |
| `web`: typecheck + build | OK |
| 15-part 3+2 benchmark (Mode B) | 17/17 machined bodies pass our verifier and the external oracle |

## What changed (all in `zerocam/`, each with tests in `tests/test_r4_wild_step_gaps.py`)
Safety
- Mill programs home Z in machine coordinates (`G53 G00 Z0`) before the first tool (Fanuc + Haas).
- Tool reach is physical (`zerocam/cam/tool_reach.py`): stickout <= 15 x shank diameter, hole depth <= 12xD
  (drill) / 10xD (endmill). Before, a 5 mm endmill was posted at 249 mm stickout and a 0.44 mm drill at 35 mm,
  and the 3+2 verifier computed deflection but never enforced it. The verifier now fails over-reach tools.
- A 2-axis lathe can no longer pass a part with off-axis holes. Before, io1_cm passed at 99.6% "complete"
  while its 6 bolt holes could not be made. These parts now escalate to 3+2 (io1: oracle PASS, 7/7 holes).
- Coil springs are bought, never milled (the only verifier-PASS / oracle-FAIL case in the corpus).
- Tilted-plane clearing always uses the tool it was planned for (it could run with the last hole drill).

Coverage / completeness
- Auto-routed lathe bodies that fail verification are re-planned as 3+2 (kept only if every check passes).
- Tilted-plane raster regions clipped above the vise keepout (lines were dropped whole).
- Side planes for side faces hidden from +Z; tall parts re-cut deep levels with the long 12 mm tool.
- Tilted-plane work origin above parts modelled far above Z0 (Fanuc G68.2 origin; Haas G254 skips the
  plane with an NC comment, since G254 has no origin).
- False rejections removed: bolt circles read as "bearing raceways"; annular reliefs read as blocked holes;
  sharp-cornered thin walls (hex spacers, milled angles) read as press-brake sheet metal.
- False "bought-in" removed: threaded blocks/brackets classed as screws.

Measurement
- The auditor completeness metric cannot resolve 1 mm on large parts: a perfectly faced 315x105x225 box
  scores 32%, a 600x640 plate 51%. `out/r5/hires_metric.py` keeps the algorithm, uses a resolution budgeted
  for CAMotics memory, and scores perfect boxes 100% at 30, 315 and 600 mm.

## 15-part 3+2 benchmark (Mode B, high-resolution completeness)
t_joining 99.9, linkrods 100, shf08 95.3, sc8uu 93.1 / 92.3 / 83.3, featuretype 88.3, kp08 84.7,
gantry 81.7, kfl08 78.8, dm1 78.9 / 62.5 / 68.4, pythonocc 75.5 (auditor metric said 26%), hirth 73.4,
sg1 71.8, base_interface 70.3 (auditor metric said 34%). Every machined body: verifier PASS + oracle PASS.

## 266-part random-internet benchmark (Mode A = plain RFQ, Fanuc)
Corpus: 170 GitHub repos (code search, one file each), 82 FreeCAD-library parts, 15 stepcode files.
One firearm suppressor part was removed from the corpus.

Same 50 parts, old code -> final code: machined with all checks passing 38 -> 44; blocked by our
verifier 3 -> 0; verifier-PASS/oracle-FAIL 0 -> 0.

Final corpus (312 bodies, before the last two fixes): 209 machined with every check passing, 55 rejected
with a reason, 42 bought-in, 5 blocked by our verifier, 1 verifier-PASS/oracle-FAIL (the spring, now
fixed), 14 files with no solid geometry, 5 benchmark timeouts, 1 out-of-memory (600 mm dishwasher).
Re-run of the 20 affected parts on the final code: 9 more parts machined with verifier + oracle PASS,
the spring is bought-in, 0 disagreements.
Timeout re-check (40 min limit): c051 cycloid housing 3+2 verifier+oracle PASS (21 min of external
checks), c142 axle adapter 3+2 verifier+oracle PASS (13 min), c221 sprocket 3-axis verifier PASS,
c244 caisson lathe verifier FAIL (not shipped), c253 stepcode MAINBODY_FRONT still times out: its
compile alone runs over 10 minutes (a real performance bug, see open items).

## Still open (honest list)
1. No real chip has been cut. Everything is proven in simulation (CAMotics + oracle). This needs a machine.
2. Bottom faces need a second clamping (flip); single-clamping B -35..120 cannot reach them.
3. Laser: 5 of 33 laser bodies are blocked by our verifier (kerf crossing a cutout near the edge; a
   contour lost before the DXF). Safe (never shipped) but not produced.
4. Performance: one 87 KB STEP (stepcode MAINBODY_FRONT) compiles for more than 10 minutes; most parts
   compile in under a minute. Large assemblies can exceed memory (a 600 mm appliance model, killed by the cap, nothing else affected).
5. Standard parts are only partly recognised: hex standoffs, T-nuts, small motors and steel profiles are
   still quoted as machined parts (low completeness). Rolled steel profiles are labelled "bent sheet metal".
6. Haas: steep planes on parts modelled far above Z0 are skipped (G254 has no work origin).
7. Real completeness on 3+2: median ~82%, p25 ~62% on random parts; walls are still finished only at
   Z levels on curved/sloped surfaces (no 3D ball-end finishing).

## Live Drex (drex-max-v1.2) vs offline fallback
- Routing on 22 labelled internet STEP files (no drawings): offline 16/22, live 16/22, 0 of 23 bodies
  decided differently. On its own Drex missed the same bought-in parts and proposed laser for a bent
  bracket and a steel angle; the geometry rules overrode it correctly. Script: out/r5/drex_ab.py.
- Drawing reading on 10 fixture parts (answer key read by hand from drawing + email): offline 37/48,
  live 48/48 (material 10/10, finish 9/9, tightest tolerance 9/9, Ra 10/10, threads 10/10).
  Script: out/r5/drex_drawings.py. Caveat: clean generated drawings that the project's tests also use.
- Bug found and fixed: the offline path ignored "1018 Mild Steel" (also 5052, brass, Delrin) in the RFQ
  email and quoted 6061. Test: test_offline_material_follows_rfq_email_for_mild_steel.
- Full pytest after the fix: 185 passed, 0 failed; sha256 of eval_3plus2 unchanged.

## Drex per-feature binding of drawing callouts (experiment; wired in, see next section)
Code lists candidate holes and flat faces from the B-Rep; Drex sees the drawing plus the feature list.
6 parts (bearing block, manifold plate, optical base, valve body, rotated L bracket, impeller), 23 callout sets.
- Today's behaviour (part-level): 18/23 sets exact; tolerance and Ra are applied to every hole / face
  (bearing block: all 5 holes treated as +/-0.010 instead of the one O28 bore).
- Final design: 23/23 sets exact.
  - Holes: one Noul per hole per property (tapped / tight-or-H7 / angled); code drops pocket corner radii
    first (v1 had one confident false positive on a corner radius). Separation: yes >= 0.95, no <= 0.16.
  - Faces (Ra): independent Nouls failed (O-ring floor scored 0.13). One Choice over faces + "none", repeated
    with chosen faces removed + "no other face" (shrinking loop): 6/6 exact, choices at p 0.82-0.99.
- Scripts: out/r5/feat_candidates.py, drex_binding.py, drex_ra_choice.py, drex_ra_loop.py.
- Caveats: 6 clean generated drawings; answer key and feature wording by the same author; Box untested.

## Per-feature binding wired into the pipeline, CAM and verifier
- `zerocam/decision/feature_binding.py`: candidates from the analyzer (machining frame); hole Nouls (tapped,
  tight) and the Ra shrinking Choice loop; code checks (a tapped hole must fit the called-out thread; a tight
  hole that may be a thread keeps the tolerance part-level; every Ra face must map to top facing, bottom
  facing or a pocket floor). Uncertain answers (0.25 < p < 0.75, Ra pick < 0.70) leave that callout part-level.
- `compile_rfq` step 3b runs it with live Drex for 3-axis mill bodies that have a drawing
  (`ZEROCAM_FEATURE_BINDING=0` turns it off). Offline mode is unchanged.
- CAM (`mill_3axis.py`): bound holes carry `tolerance_callout` / `thread_callout`; unbound holes are no longer
  tapped or precision bored by the part-level rule; Ra skims run only on bound faces. Each setup writes a
  `per_feature_callouts` record of what it actually did.
- Verifier: `check_bound_callouts` fails the part (INCOMPLETE_MACHINING) for each bound callout that was not
  machined on its feature; warns when a CAM path (3+2) does not apply callouts per feature.
- Live check through the wired module (out/r6/live_binding.py): 7/7 callout sets exact on 5 parts, no fallbacks.
- End to end (valve RFQ, live Drex, out/r6/e2e_valve.py): taps on hole_1-4 (OP10), precision bores on the two
  Ø8 dowels and Ra skim on the O-ring recess floor only (OP20); no Ra skim on top/bottom facing or the top
  pocket; both setups verify PASS.
- Found by the full suite: on the brutal manifold ("BORE TOLERANCE ±0.015" with no leader, only M6 taps) Drex
  put the tolerance on the taps; the part lost its thread milling. Fixed with the thread/tight conflict rule.
- Gates: pytest 198 passed (13 new in tests/test_r6_feature_binding.py), sha256 OK, oracle self-test OK, web OK.
- Limits: 3+2 CAM still ignores callouts (warning only); Ra on side walls or angled faces stays part-level;
  on the repo fixtures the old diameter heuristic already picked the right bores, so the main gain there is Ra.
