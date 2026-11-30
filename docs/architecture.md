> Detailed module reference written during development. The test counts and sample output below are from an early version; current results are in [evaluation.md](evaluation.md).

# Zero-CAM — Autonomous Multi-Body Manufacturing Compiler

Zero-CAM compiles multi-body CAD RFQ packages (`.step`/`.stp` assemblies, messy RFQ emails, and 2D engineering drawings) into verified RS-274 CNC G-code (`.nc`), 2D laser `.dxf` contours, DFM rejection reports, physics/voxel verification proof certificates, and binding itemized quotes — backed by a FastAPI API and a Three.js engineering workbench.

## Architecture (Modules A–F)

```text
RFQ Directory (.step/.stp + email .txt/.md + drawings .png/.jpg/.pdf)
   │
   ▼  zerocam/rfq_parser.py
RfqBundle (<=1024px PNG drawings, extracted quantity & hints)
   │
   ├─► Module A: zerocam/cad/ (XCAF STEP B-Rep analyzer, canonical MCS, STL, multiview PNG)
   │
   ├─► Module B: zerocam/decision/ (Drex Max v1.1 POST /v1/systemone + deterministic policy)
   │
   ├─► Module C: zerocam/cam/ (3-axis mill, 2-axis lathe, sheet-metal DXF/laser, DFM rejection)
   │
   ├─► Module D: zerocam/verify/ (independent RS-274 parser, 3D voxel sim, Kienzle physics,
   │                              closed-loop auto-repair <= 3 iterations, SHA-256 cert)
   │
   ├─► Module E: zerocam/quote/ (bar/round/sheet nesting, cycle timing, CostBreakdown, qty breaks)
   │
   └─► Module F: zerocam/pipeline.py + zerocam/cli.py + zerocam/server.py + web/ (Three.js UI)
```

| Module | Package / Path | Responsibility |
|---|---|---|
| **RFQ Parser** | `zerocam/rfq_parser.py` | Discovers `.step`/`.stp`, `.txt`/`.md`, and `.png`/`.jpg`/`.pdf` (renders PDF via `pdftoppm`/`gs`, resizes to `<=1024px` wide PNG), extracts requested quantity & hints. |
| **A — B-Rep CAD** | `zerocam/cad/` | OpenCASCADE XCAF (`MDTV-XCAF`) solid traversal preserving body names/transforms, holes/counterbores, pockets & depth-to-radius ratios, undercuts, rotational symmetry, sheet-metal detection, MCS `.stl` export, and `1024x768` multiview PNG rendering. |
| **B — Multimodal Decision & Policy** | `zerocam/decision/` | `DrexClient` (`drex-max-v1.1` on `/v1/systemone` with `<6k` state tokens, `<=8` images `<=1024px`, `<4 MiB` payloads, `Retry-After` backoff) + deterministic policy thresholds, B-Rep DFM hard stops, and 2D drawing callout injection (`±0.015mm`, taps, `Ra 0.8 µm`). |
| **C — Deterministic CAM** | `zerocam/cam/` | `tool_library.json` (19 tools) & `materials.json` (7 materials); `mill_3axis.py` (`shapely` pocket/profile clearing in canonical MCS), `lathe_2axis.py` (`G18` XZ diameter mode), `sheet_metal.py` (`ezdxf` + laser `.nc`), `compiler.py` (`*_dfm_rejection.json` for unmachinable bodies). |
| **D — Independent Verifier & Repair** | `zerocam/verify/` | Decoupled RS-274 line parser, vectorized 3D NumPy voxel stock/target/fixture simulator, Kienzle cutting physics (`11.0 kW`, `12000 RPM`, `0.05/0.015 mm` deflection limits), closed-loop auto-repair (up to 3 iterations), and SHA-256 proof certificates. |
| **E — Nesting & Quoting** | `zerocam/quote/` | Matches `3000 mm` rectangular/round bars and `1220x2440 mm` sheet plates, computes G-code kinematic cycle time, itemized 2-decimal `CostBreakdown`, strict monotonic `[1, 10, 50, 100]` quantity breaks, `quote.json`, and `quote.md`. |
| **F — Pipeline, CLI, API & Web UI** | `zerocam/pipeline.py`, `zerocam/cli.py`, `zerocam/server.py`, `web/` | End-to-end `compile_rfq`, `zerocam` CLI (`compile`/`verify`/`serve`), FastAPI backend (`/api/health`, `/api/fixtures`, `/api/compile`, `/api/artifacts/...`), and `#0E1116` Vite/React/Three.js CAD/CAM workbench. |

---

## Setup & Installation

### Prerequisites
- Linux x86_64 with Python `>=3.11,<3.13` and `uv`
- Node.js + `pnpm` (for building `web/`)
- `pdftoppm` (`poppler-utils`) or `gs` (Ghostscript) for PDF 2D drawing rasterization

### 1. Create Python `.venv` and install `zerocam`

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

### 2. Configure `.env`

Create `.env` in the repository root (never commit `.env`):

```env
NACE_API_KEY=<your-nace-api-key>
NACE_BASE_URL=https://console.nace.ai
```

### 3. Build the Web Workbench

```bash
cd web && pnpm install && pnpm run build && cd ..
```

---

## Usage & Commands

### One-Line Demo Launch (Web Workbench + API)

Starts FastAPI serving both `/api/*` endpoints and the compiled `web/dist/` Three.js workbench at `http://127.0.0.1:8000`:

```bash
.venv/bin/zerocam serve --host 127.0.0.1 --port 8000
```

### CLI: Compile an RFQ End-to-End

```bash
.venv/bin/zerocam compile fixtures/rfq_brutal_assembly --out out/brutal_demo
```

Useful options:
- `--offline`: skip live Drex API calls and use deterministic geometry heuristics
- `--resolution 0.5`: set voxel simulation grid resolution in mm
- `--json`: print the full `CompileManifest` JSON to stdout

### CLI: Standalone G-Code Verification

```bash
# Verify clean NC program (exits 0 on PASS)
.venv/bin/zerocam verify out/simple_demo/cam/simple_bracket_OP10_TOP.nc \
  --step fixtures/rfq_simple_bracket/simple_bracket.step \
  --material AL6061-T6

# Verify adversarial rapid-crash NC program (exits 1 on FAIL)
.venv/bin/zerocam verify fixtures/adversarial_gcode/rapid_crash.nc \
  --step fixtures/rfq_simple_bracket/simple_bracket.step \
  --material AL6061-T6
```

### Fixture Generation & Full Evaluation Suite

```bash
# Regenerate deterministic benchmark fixtures (rfq_simple_bracket, rfq_brutal_assembly, adversarial_gcode)
.venv/bin/python scripts/generate_fixtures.py

# Optional: fetch public-domain external STEP samples into fixtures/rfq_external_sample/
.venv/bin/python scripts/fetch_sample_cads.py

# Run all 5 pytest evaluation gates + web TypeScript/Vite production build check
./scripts/run_full_eval.sh
```

Observed `./scripts/run_full_eval.sh` result: **73 passed** across `tests/test_cad_analysis.py` (6), `tests/test_verifier_adversarial.py` (21), `tests/test_drex_live.py` (5), `tests/test_e2e_compile.py` (22), and `tests/test_quote_and_ui.py` (19), plus clean `web/` `tsc --noEmit` and `vite build` (exit `0`).

---

## Real Observed Sample Output (`rfq_brutal_assembly`)

Running:

```bash
.venv/bin/zerocam compile fixtures/rfq_brutal_assembly --out /tmp/zerocam_readme_demo
```

Observed CLI output:

```text
Zero-CAM Compile [COMPLETED] job_id=zerocam_readme_demo
  RFQ: rfq_brutal_assembly | Bodies: 4 | Duration: 5.18s
  Drex cost: $0.000528
  - manifold_block: cnc_3axis_mill (AL6061-T6) [OK] [ESCALATED]
  - drive_shaft: cnc_2axis_lathe (SS304) [OK] [ESCALATED]
  - mounting_plate: laser_sheet_metal (AL6061-T6) [OK] [ESCALATED]
  - dfm_trap_housing: unmachinable_requires_5axis_or_edm (AL6061-T6) [DFM_REJECTED] [ESCALATED]
  - Verify manifold_block [OP10_TOP]: PASS (completeness=100.0%, repairs=0, cert=8702a6dcc894)
  - Verify drive_shaft [OP10_LATHE]: PASS (completeness=100.0%, repairs=0, cert=df0f9f96f12c)
  - Verify mounting_plate [OP10_LASER]: PASS (completeness=100.0%, repairs=0, cert=a9f6f0bc32c5)
  - Verify dfm_trap_housing [SKIPPED]: SKIPPED (completeness=0.0%, repairs=0, cert=79052631d2a7)
  Quote Total: $1,293.70 -> /tmp/zerocam_readme_demo/quote.md
  Manifest: /tmp/zerocam_readme_demo/manifest.json
```

Excerpt from generated `quote.md` (`24,036` total Drex tokens, `$0.000528` API spend):

| Body | Process | Material | Status | Cycle (s) | Stock Spec | Util % | Scrap % | Unit ($) | Total ($) |
|---|---|---|---|---:|---|---:|---:|---:|---:|
| `manifold_block` | `cnc_3axis_mill` | `AL6061-T6` | `quoted` | 667.0 | AL6061-T6 Bar 76.2x30x3000mm | 52.9% | 47.1% | $37.37 | $373.70 |
| `drive_shaft` | `cnc_2axis_lathe` | `SS304` | `quoted` | 1408.6 | SS304 Round Ø35 x 3000mm | 34.9% | 65.1% | $80.42 | $804.20 |
| `mounting_plate` | `laser_sheet_metal` | `AL6061-T6` | `quoted` | 21.5 | AL6061-T6 Sheet 1220x2440x3mm | 76.2% | 23.9% | $11.58 | $115.80 |
| `dfm_trap_housing` | `unmachinable_requires_5axis_or_edm` | `AL6061-T6` | **DFM_REJECTED** | 0.0 | N/A | 0.0% | 0.0% | $0.00 | $0.00 |

Assembly quantity breaks (strictly monotonic unit price decay):
- **Qty 1:** `$406.06 / unit` (`$406.06` total)
- **Qty 10:** `$129.37 / unit` (`$1,293.70` total)
- **Qty 50:** `$101.68 / unit` (`$5,084.00` total)
- **Qty 100:** `$96.75 / unit` (`$9,675.00` total)

Generated Verification Proof Certificates:
- `manifold_block` (`OP10_TOP`): `PASS`, `100.0%` completeness, `0` gouge voxels, `0` physics violations, SHA-256 `8702a6dcc8948034d4b84d3bbc78bc0c70ca70507f612a20b64ee7e69970dea4`
- `drive_shaft` (`OP10_LATHE`): `PASS`, `100.0%` completeness, `0` gouge voxels, `0` physics violations, SHA-256 `df0f9f96f12c8129ae2a56741a89c69d5a3e7c037b84184b37807ef9380c01f3`
- `mounting_plate` (`OP10_LASER`): `PASS`, `100.0%` completeness, `0` gouge voxels, `0` physics violations, SHA-256 `a9f6f0bc32c523587cea151583a56d22cc9fde46d0c10ce2d9a5ee6d8cdb819c`
- `dfm_trap_housing` (`SKIPPED`): `dfm_trap_housing_dfm_rejection.json` emitted (no `.nc` generated), SHA-256 `79052631d2a79c5d84c09aa62253a5820ed330f487ca867b080db59d5053da79`

---

## Known Limitations & Engineering Assumptions

1. **Canonical Machining Coordinate System (MCS)**: 3-axis milling assumes each part is oriented with XY centered at `(0, 0)`, part top at `Z = 0.0`, part bottom at `Z = -dz`, stock allowances `+1.0 mm` top facing, `+2.0 mm` XY margin, `+4.0 mm` bottom workholding carrier, and vise keep-out at `Z <= -dz - 1.5 mm`.
2. **Process Scope**: Compilation covers 3-axis vertical CNC milling (`OP10_TOP` / `OP20_BOTTOM`), 2-axis OD/bore lathe turning (`G18` XZ diameter mode), and 2D sheet-metal laser cutting (`DXF` + `NC`). Parts requiring 4/5-axis simultaneous indexing, wire/sinker EDM, or bent sheet-metal forming (undercuts or pocket depth-to-radius ratios `>= 10:1`) are flagged and rejected at the DFM policy gate.
3. **Verification Modalities**: 3-axis milling runs full 3D NumPy voxel stock-removal simulation (`0.5 mm` default resolution, scaled automatically on very large volumes) with 1-voxel eroded target gouge protection and Kienzle cutting physics (`11.0 kW` max spindle power, `12000 RPM` max, `0.05 mm` rough / `0.015 mm` finish cantilever deflection limits). 2-axis lathe and sheet-metal laser run XZ diameter-profile / 2D contour and kerf verification rather than full 3D voxel sweeps.
4. **Stock Nesting & Shop Costing**: Rectangular and round bars use 1D pitch-along-bar nesting (`3000 mm` stock, `3.0 mm` kerf), and sheet plates use rectangular bounding-box grid nesting (`1220x2440 mm`) rather than true-shape irregular polygon nesting; unused bar lengths apply a partial remnant-handling charge rather than writing off entire commercial bars on low-quantity orders. Hourly shop rates (`$85/hr` mill, `$95/hr` lathe, `$110/hr` laser, `15 min/setup`) and default material catalogs reside in `zerocam/cam/materials.json` and `zerocam/quote/quoting.py`.
5. **Live Drex vs Offline Mode**: Multimodal 2D drawing inspection (`±0.015mm` tolerances, tap callouts, `Ra` roughness) and semantic RFQ disambiguation require a valid `NACE_API_KEY` in `.env` and network access to `NACE_BASE_URL` (`https://console.nace.ai`). Passing `--offline` uses geometry-only heuristics without 2D drawing vision analysis.
6. **Web Workbench & Browser Tests**: `zerocam serve` requires `web/dist/` to be built (`cd web && pnpm run build`). Headless Playwright UI tests additionally require Chromium binaries installed for Playwright.
