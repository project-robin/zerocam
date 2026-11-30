# Design System: Zero-CAM Daylight Hardware Studio

## 1. Visual Direction & Approachability
A bright, calm **Daylight Hardware Studio** designed so both non-technical estimators and CNC engineers can immediately understand part status, manufacturability, and pricing without losing any engineering depth.
- **Guided Launch State:** Opens into a centered 2-column intake card over the `#E7ECF2` daylight 3D stage—pairing a 3-step plain-English workflow and drag-and-drop zone with clickable sample projects. Empty sidebars stay hidden until a job compiles.
- **Compiled Workbench:** 3-pane layout (`280px` Parts list, fluid `1fr` Three.js daylight stage, `460px` Guided Inspector) separated by `8px` `--ground` (`#F3F5F7`) gutters, collapsing cleanly to a single vertical stack below `1024px`.

## 2. Color Tokens
- **Canvas Ground (`#F3F5F7`):** App background and structural `8px` gutters.
- **Surface (`#FFFFFF`) & Recessed Well (`#EEF1F5`):** Top bar, Parts panel, Guided Inspector, Launch card, table headers, and segmented control tracks.
- **Daylight 3D Stage (`#E7ECF2`):** Soft neutral CAD backdrop where machined aluminum (`#8FA0B2`) with dark `#2C3744` edges reads clearly.
- **Ink Hierarchy (`#17202A`, `#4A5768`, `#687586`):** WCAG AA readable text.
- **Primary Brand Accent (`#0E6BA8`):** Deep cerulean for primary CTAs, active tabs, selected part rail, focus rings, and active toolpath trail.
- **Plain-English Status Colors:**
  - **Ready / Cutting (`#16794B` on `#E6F6EE`):** Verified parts and cutting toolpaths (`#137A4B`).
  - **Needs Review / Plunge (`#9A5B00` on `#FEF3DC`):** Human review flags and plunge/drill moves (`#C87600`).
  - **Redesign Needed / Rapid (`#C22E24` on `#FDECEB`):** DFM rejections, collisions, and rapid moves (`#D93829`).
  - **Buy COTS (`#5A469C` on `#F1EEFA`):** Off-the-shelf purchased hardware, visually distinct from machined green.

## 3. Typography & Hierarchy
- **UI & Headings:** `Plus Jakarta Sans` (400/500/600/700) with `tabular-nums` and sentence-case labels throughout.
- **Technical Readouts Only:** `JetBrains Mono` (400/500) reserved strictly for G-code commands, XYZ coordinates, NC/DXF filenames, SHA-256 hashes, and setup/WCS codes (`OP10_TOP`, `G54`).
- **One Bold Element:** The **Part Verdict Banner** at the top of the inspector—delivering a plain-English status pill, a 1-sentence verdict, and a 4-stat summary strip (`Unit price`, `Machine time`, `Material`, `Setups`) before diving into tabs (`Overview`, `3D Proof`, `Shop Setup`, `Quality Check`, `Quote & Files`).

## 4. Restraint, Motion & Rejected Explorations
- **One Orchestrated Motion:** A `200ms` staggered `pill-reveal` on Parts list status pills when a new compilation completes, honoring `@media (prefers-reduced-motion: reduce)`.
- **Tried & Rejected:**
  1. *All-dark CNC control screen:* Fatiguing for reading dense BOM and tolerance tables; felt like a generic dark dashboard.
  2. *Heavy ASME olive/charcoal drafting sheet:* Too technical and intimidating for non-technical reviewers.
  3. *Generic Swiss white/cobalt template:* Too sterile and lacked clear plain-English hierarchy.
