# Design system: shop floor

The workbench is for estimators and CNC programmers. It has one job: say whether each part can be
made, and show the proof.

## Palette
| Token | Hex | Use |
|---|---|---|
| `--graphite` | `#23272C` | Top bar, like a machine control pendant |
| `--ground` | `#E4E6E8` | Aluminium background and gutters |
| `--surface` | `#FBFBFA` | Flat plate panels (1px borders, no shadows) |
| `--brand` | `#2443A6` | Layout-fluid blue: actions, active tabs, tool trail |
| `--ok` / `--warn` / `--bad` | `#1B7A4A` / `#985A00` / `#BE3329` | Verified / review / rejected |
| `--cots` | `#5A469C` | Bought-in hardware |

## Type
- Archivo (variable width). Headings and part names use the condensed width (`--stretch-head: 88%`,
  the launch headline 78%); body text uses the normal width.
- JetBrains Mono only for G-code, coordinates, setup codes and hashes.

## The one loud element
Each part's verdict is an inspection stamp in the inspector header ("Verified", "Not verified",
"Redesign needed", "Buy, don't make", "Needs review", "Not simulated"). It is the only animation:
a 260 ms press when the part or its verdict changes, turned off by `prefers-reduced-motion`.

## Layout
- Launch: intake on the left (drop zone, controller, AI switch, sample jobs), and on the right the
  five steps every file goes through. The same steps stay on screen while a job compiles.
- Workbench: parts list (280px), 3D stage, inspector (460px). One column below 1024px.
- The top bar shows job controls only once a job exists.

## Words
Plain verbs, sentence case. "Read drawings with AI" says what is sent and where in its tooltip.
Errors say what failed and what to do next.
