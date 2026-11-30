# Design decisions

Why Zero-CAM is built the way it is. Each entry gives the decision, the reason, and what was tried
and dropped. (Draft: rewrite each entry in your own words before you rely on it in an interview.)

## 1. The model decides only what code cannot

**Decision.** Geometry, toolpaths, simulation and cost are deterministic code. A model is asked only
for judgments: what a drawing says, which hole a callout belongs to, and which process fits when the
geometry is ambiguous.

**Why.** Everything with a right answer must be repeatable and testable. A model is useful where the
input is a picture or loose text, and code would need a hand-written parser for every drawing style.

**Evidence.** Process routing without drawings: rules 16/22, model 16/22. The model added nothing, so
the geometry rules keep the final say. Drawing reading: rules 37/48, model 48/48. There the model earns
its place.

## 2. Small typed questions, not one big prompt

**Decision.** Each judgment is a yes/no question (probability of yes) or a choice from a list the code
builds, such as "is hole H3 tapped?" or "which of these faces carries Ra 0.8?". There is no free-text
generation.

**Why.** Code can act on a probability. A paragraph has to be parsed and trusted. A list the code built
also means the model cannot invent a hole that does not exist.

## 3. Uncertain answers fall back to the safe rule

**Decision.** A probability of 0.75 or more counts as yes and 0.25 or less as no. Anything in between
leaves that callout part-level, which is the old behaviour of applying the tightest tolerance or
finish to every feature. An Ra choice needs a top probability of at least 0.70.

**Why.** Falling back can only add machining time, never remove a finishing step a drawing asked for.
Being wrong in the expensive-but-safe direction is acceptable. Being wrong the other way scraps parts.

## 4. Code checks every model answer

**Decision.** A hole marked tapped must fit the tap drill or major diameter of the called-out thread.
An Ra face must map to something the CAM can finish (top facing, bottom facing or a pocket floor). A
hole that might be a thread cannot also be marked as a tight bore.

**Why it exists (bug story).** On the "brutal manifold" test part, the drawing said "BORE TOLERANCE
±0.015" with no leader line, and the only holes were M6 taps. The model put the tolerance on the taps.
The CAM then treated them as precision bores and stopped thread milling them. The full test suite
caught it. The fix was a code rule, not a prompt change: if a hole may be a thread, its tolerance stays
part-level.

## 5. Per-feature binding: one question per hole, a shrinking choice for faces

**Decision.** Holes get one yes/no question per property. Faces get a single choice over all candidate
faces plus "none". The chosen face is removed, "no other face" is added, and the question repeats, for
up to 4 rounds.

**Tried and dropped.** Independent yes/no questions per face. The O-ring groove floor scored 0.13
even though the drawing clearly called it out, because each face was judged without seeing the others.
Comparing faces against each other fixed it (6/6 exact, picks at 0.82 to 0.99).

## 6. The verifier shares no code with the CAM

**Decision.** `zerocam/verify/` has its own G-code parser, voxel simulation and cutting-physics model.
It reads only the NC file, the target shape and the setup.

**Why.** If the verifier reused the CAM's geometry, a CAM bug would be invisible to it. An independent
reader catches what the CAM thinks it did but did not.

## 7. An external judge the code is not allowed to edit

**Decision.** `eval_3plus2/` holds an oracle (LinuxCNC `rs274` and CAMotics) plus 8 deliberately
crashing programs. A SHA-256 manifest guarantees nobody edits it to make results look better.

**Why.** Self-graded tests drift toward passing. A frozen outside judge keeps "verified" honest. The one
case where our verifier passed and the oracle failed (a coil spring being milled) led to a fix: springs
are bought, not machined.

## 8. Reject with a reason rather than produce something wrong

**Decision.** Trapped undercuts, deep narrow pockets, tools that would stick out too far, and
off-axis holes on lathe parts are all rejected or escalated, with the reason and a redesign suggestion.

**Why.** A wrong program costs a crashed spindle. A rejection costs a phone call.

## 9. Measure what you claim

**Decision.** The completeness metric was rewritten when it turned out to score a perfectly faced
315 mm box at 32%, because its voxel grid was too coarse for large parts. The internet benchmark uses
random public STEP files, not files picked to pass.

**Why.** A metric that cannot tell good from bad output would make every later decision guesswork.

## Likely interview questions

- Why not let a large model write the G-code directly? (It can't be checked line by line against
  physics, and one bad line crashes a machine. The model only picks; code writes and checks.)
- How do you know the model's probabilities mean anything? (Thresholds came from labelled runs: yes
  answers at 0.95 or more, no answers at 0.16 or less, with a wide band of fallback in between.)
- What happens when the model service is down? (Binding is skipped with a recorded reason, and the
  part-level rules run. Offline mode runs everything without it.)
- What would you build next? (Cut real parts. Then compare quotes against a real shop's history.)
