# Zero-CAM

[![CI](https://github.com/project-robin/zerocam/actions/workflows/ci.yml/badge.svg)](https://github.com/project-robin/zerocam/actions/workflows/ci.yml) [![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)

**RFQ in, verified G-code and a quote out.** Zero-CAM takes what a machine shop receives from a
customer (a STEP model, 2D drawings and an email), decides how each part gets made, writes the CNC
program, replays it in a separate simulator, and prices the job.

![Zero-CAM demo: a four-part RFQ compiled, verified and quoted](docs/demo/zerocam-demo.gif)

[Watch the full 80-second demo (MP4)](docs/demo/zerocam-demo.mp4)

## What it does

| Step | What happens |
|---|---|
| Read the files | STEP assembly split into bodies; drawings rasterised; quantity, material and finish read from the email. |
| Route each part | 3-axis mill, 3+2 indexed mill, lathe, laser, buy off the shelf, or reject with a reason and a redesign suggestion. |
| Write the program | Toolpaths and G-code for Fanuc, Haas or GRBL, one program per setup. |
| Simulate every cut | A verifier that shares no code with the CAM replays the G-code for gouges, rapid crashes, fixture hits, tool reach and spindle load. Failed programs are repaired up to 3 times or blocked. |
| Price the job | Stock nesting, cycle time, setups, finishing and quantity breaks, part by part. |

## Where the model is used, and where it is not

A model (Drex by [Nace.AI](https://nace.ai), via typed yes/no and choice questions) is used only where
ordinary code needs judgment: reading drawings, and tying each callout (a tolerance, a thread, a
surface finish) to the hole or face it belongs to. Code checks every answer. A thread has to fit the
hole, an Ra callout has to land on a face the CAM can finish, and any answer between 0.25 and 0.75
probability falls back to the safe part-level rule. Everything with a right answer (geometry,
toolpaths, simulation, cost) is deterministic code. Without an API key, everything runs on geometry
rules only.

## Results

All numbers are from this repository's own harness, measured in November 2026 with Drex model
`drex-max-v1.2`. Read them with the caveats below.

| Measure | Result |
|---|---|
| Random internet STEP files (266 files, 312 bodies, Fanuc) | 209 bodies machined with our verifier and the external simulator both passing; 55 rejected with a reason; 42 recognised as bought-in; 5 blocked by our verifier; 0 passed by our verifier but failed by the external one |
| 3+2 benchmark, 15 parts | Every machined body passes our verifier and the external simulator. Material removed vs target: median about 82%, worst quarter below about 62% |
| Reading 10 drawings (48 fields) | Geometry rules 37/48, with the model 48/48 |
| Tying callouts to features (23 callout sets) | Part-level rules 18/23, per-feature binding 23/23 |
| Choosing the process without drawings (22 files) | Rules 16/22, model 16/22: no gain, so the rules decide |
| Adversarial G-code (8 crash programs) | 8/8 rejected by the external simulator and by our verifier |
| Test suite | 198 tests passing |

The external simulator is CAMotics plus LinuxCNC's `rs274` interpreter, run from an evaluation folder
that the code is not allowed to change (checked by `sha256sum -c eval_3plus2/SHA256SUMS`).

**Caveats.** No part has been cut on a real machine yet; everything is proven in simulation. The
drawings are clean and computer-generated, and the same person wrote the answer keys. Quotes have not
been compared with a real shop's prices. Full details: [docs/evaluation.md](docs/evaluation.md).

## Screens

| Launch | Verified part |
|---|---|
| ![Launch screen](docs/images/launch.png) | ![Workbench with a verified part](docs/images/workbench.png) |
| **Rejected part, with redesign savings** | **Simulation proof** |
| ![Rejected part](docs/images/rejected-part.png) | ![3D proof tab](docs/images/proof-tab.png) |

## Run it

Needs Linux x86_64, Python 3.11 or 3.12 with [uv](https://docs.astral.sh/uv/), and Node with pnpm
for the web app. `pdftoppm` (poppler) is needed for PDF drawings.

```bash
uv sync                                           # Python deps, including OpenCASCADE
uv run zerocam compile fixtures/rfq_simple_bracket --offline --out out/demo
```

That writes G-code, a verification report per setup, a setup sheet and `quote.md` to `out/demo/`.
`--offline` uses geometry rules only, so no API key is needed.

Web workbench:

```bash
(cd web && pnpm install && pnpm run build)
uv run zerocam serve                              # http://127.0.0.1:8000
```

To read drawings with the model, put `NACE_API_KEY=...` in a `.env` file in the repo root and turn on
"Read drawings with AI" in the app. With the switch off, nothing leaves your machine.

Tests:

```bash
uv run pytest -m "not slow and not external_tools and not live_api and not local_fixtures"   # fast set, about 2 min
uv run pytest                                     # everything, about 50 minutes
```

The full suite also needs CAMotics and LinuxCNC's `rs274` on the PATH, a `NACE_API_KEY` for the live
model tests, and the two McMaster-Carr models described in `fixtures/external_unseen/README.md`.
Markers are explained in `tests/conftest.py`.

## Repository

```text
zerocam/
  cad/        STEP analysis: bodies, holes, pockets, faces, machining frame
  decision/   process routing, drawing reading, per-feature callout binding
  cam/        3-axis, 3+2, lathe and laser toolpaths; Fanuc/Haas/GRBL posts
  verify/     independent G-code verifier, voxel simulation, cutting physics, repair loop
  quote/      stock nesting, cycle time, cost breakdown
  pipeline.py compile_rfq: the end-to-end flow
web/          React + Three.js workbench
eval_3plus2/  frozen external evaluation harness (never edited by the code)
fixtures/     sample RFQs and adversarial G-code
tests/        pytest suite
docs/         evaluation report, architecture reference, design notes
```

## Known limits

- Bottom faces that need a second clamping (a flip) are not machined on 3+2 parts.
- Curved and sloped walls are finished at Z levels only; there is no 3D ball-end finishing.
- Per-feature callouts apply to 3-axis milling; the 3+2 path still applies them part-wide.
- Some standard parts (hex standoffs, T-nuts, small motors) are quoted as machined parts.
- A few large or unusual STEP files compile slowly (one 87 KB file takes over 10 minutes).

## License

[GPL-3.0](LICENSE). Zero-CAM uses [pygcode](https://github.com/fragmuffin/pygcode), which is GPL-3.0,
so the project is released under the same license. Zero-CAM uses the Nace.AI API but is not
affiliated with or endorsed by Nace.AI; Nace, Nace.AI and Drex are their trademarks. Sample CAD files in `fixtures/external_unseen/` keep
their own licenses (CC-BY-3.0 and LGPL-2.1), listed in that folder's README.
