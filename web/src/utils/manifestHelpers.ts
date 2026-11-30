import type {
  ArtifactFile,
  BodyFeatures,
  BoundingBox,
  CamResult,
  CompileManifest,
  PartPolicyDecision,
  PartQuote,
  PhysicsSample,
  SetupProgram,
  ToolpathMove,
  VerificationReport,
} from '../types/manifest';
import { resolveArtifactUrl } from '../api/client';

export interface NormalizedBBox {
  xmin: number;
  xmax: number;
  ymin: number;
  ymax: number;
  zmin: number;
  zmax: number;
  dx: number;
  dy: number;
  dz: number;
}

export interface NormalizedMove {
  index: number;
  lineNo: number;
  cmd: string;
  kind: 'rapid' | 'feed' | 'plunge';
  x0: number;
  y0: number;
  z0: number;
  x1: number;
  y1: number;
  z1: number;
  feed: number;
  rpm: number;
  toolId: string;
  toolDiameterMm: number;
  setupName: string;
  planeId?: string;
  bDeg?: number;
  cDeg?: number;
  twpCode?: string;
  mrr: number | null;
  powerKw: number | null;
  deflectionMm: number | null;
}

export function isCotsDecision(decision?: PartPolicyDecision | null): boolean {
  if (!decision) return false;
  if (decision.is_cots === true) return true;
  const cat = (decision.part_category || decision.drex_decision?.part_category || '').toLowerCase();
  if (cat.startsWith('cots_') || cat === 'cots') return true;
  const proc = (decision.process || '').toLowerCase();
  if (proc.includes('cots')) return true;
  return false;
}

export function formatCotsCategory(category?: string | null): string {
  const raw = (category || '').toLowerCase();
  if (raw.includes('bearing')) return 'COTS: Bearing / Ball';
  if (raw.includes('fastener') || raw.includes('screw') || raw.includes('pin')) {
    return 'COTS: Fastener / Pin';
  }
  if (raw.includes('seal') || raw.includes('ring') || raw.includes('washer')) {
    return 'COTS: Seal / Ring';
  }
  if (raw.startsWith('cots_')) {
    const suffix = raw.replace(/^cots_/, '').replace(/_/g, ' ');
    return `COTS: ${suffix.charAt(0).toUpperCase()}${suffix.slice(1)}`;
  }
  return 'Purchased Hardware (COTS)';
}

export function normalizeBBox(raw?: BoundingBox | null): NormalizedBBox {
  if (!raw) {
    return { xmin: -50, xmax: 50, ymin: -30, ymax: 30, zmin: -20, zmax: 0, dx: 100, dy: 60, dz: 20 };
  }
  const xmin = raw.x_min ?? raw.xmin ?? -50;
  const xmax = raw.x_max ?? raw.xmax ?? 50;
  const ymin = raw.y_min ?? raw.ymin ?? -30;
  const ymax = raw.y_max ?? raw.ymax ?? 30;
  const zmin = raw.z_min ?? raw.zmin ?? -20;
  const zmax = raw.z_max ?? raw.zmax ?? 0;
  return {
    xmin,
    xmax,
    ymin,
    ymax,
    zmin,
    zmax,
    dx: raw.dx ?? Math.abs(xmax - xmin),
    dy: raw.dy ?? Math.abs(ymax - ymin),
    dz: raw.dz ?? Math.abs(zmax - zmin),
  };
}

export function getBodyBBox(body?: BodyFeatures | null): NormalizedBBox {
  return normalizeBBox(body?.mcs_bbox || body?.bbox);
}

export function getStockBBox(
  body: BodyFeatures | null | undefined,
  cam: CamResult | null | undefined,
  setupId?: string
): NormalizedBBox {
  const matchingSetup =
    setupId && setupId !== 'ALL'
      ? cam?.setups?.find((s) => s.setup_id === setupId && s.stock_bbox)
      : undefined;
  const firstSetupWithStock = matchingSetup || cam?.setups?.find((s) => s.stock_bbox);
  if (firstSetupWithStock?.stock_bbox) {
    return normalizeBBox(firstSetupWithStock.stock_bbox);
  }
  const b = getBodyBBox(body);
  // Canonical MCS constants: +2mm XY stock margin, +1mm top facing, -4mm bottom carrier
  const xmin = b.xmin - 2.0;
  const xmax = b.xmax + 2.0;
  const ymin = b.ymin - 2.0;
  const ymax = b.ymax + 2.0;
  const zmin = b.zmin - 4.0;
  const zmax = b.zmax + 1.0;
  return {
    xmin,
    xmax,
    ymin,
    ymax,
    zmin,
    zmax,
    dx: xmax - xmin,
    dy: ymax - ymin,
    dz: zmax - zmin,
  };
}

export function getKeepoutZ(
  body: BodyFeatures | null | undefined,
  cam: CamResult | null | undefined,
  setupId?: string
): number {
  const matchingSetup =
    setupId && setupId !== 'ALL'
      ? cam?.setups?.find((s) => s.setup_id === setupId && typeof s.fixture_keepout_max_z === 'number')
      : undefined;
  const firstSetupWithKeepout =
    matchingSetup || cam?.setups?.find((s) => typeof s.fixture_keepout_max_z === 'number');
  if (typeof firstSetupWithKeepout?.fixture_keepout_max_z === 'number') {
    return firstSetupWithKeepout.fixture_keepout_max_z;
  }
  const b = getBodyBBox(body);
  return b.zmin - 1.5;
}

export function findDecisionForBody(
  manifest: CompileManifest | null,
  bodyName: string | null,
  bodyId: string | null,
  index: number
): PartPolicyDecision | null {
  if (!manifest?.decisions?.length) return null;
  if (bodyId) {
    const byId = manifest.decisions.find((d) => d.body_id === bodyId);
    if (byId) return byId;
  }
  if (bodyName) {
    const exact = manifest.decisions.find((d) => d.body_name === bodyName);
    if (exact) return exact;
  }
  return manifest.decisions[index] ?? null;
}

export function findCamForBody(
  manifest: CompileManifest | null,
  bodyName: string | null,
  bodyId: string | null,
  index: number
): CamResult | null {
  if (!manifest?.cam_results?.length) return null;
  if (bodyId) {
    const byId = manifest.cam_results.find((c) => c.body_id === bodyId);
    if (byId) return byId;
  }
  if (bodyName) {
    const exact = manifest.cam_results.find((c) => c.body_name === bodyName);
    if (exact) return exact;
  }
  return manifest.cam_results[index] ?? null;
}

export function findVerificationsForBody(
  manifest: CompileManifest | null,
  bodyName: string | null,
  bodyId: string | null,
  index: number
): VerificationReport[] {
  if (!manifest?.verifications?.length) return [];
  const matches = manifest.verifications.filter(
    (v) => (bodyId && v.body_id === bodyId) || (bodyName && v.body_name === bodyName)
  );
  if (matches.length > 0) return matches;
  return manifest.verifications[index] ? [manifest.verifications[index]] : [];
}

export function findPartQuoteForBody(
  manifest: CompileManifest | null,
  bodyName: string | null,
  bodyId: string | null,
  index: number
): PartQuote | null {
  const list = manifest?.quote?.part_quotes;
  if (!list?.length) return null;
  if (bodyId) {
    const byId = list.find((p) => p.body_id === bodyId);
    if (byId) return byId;
  }
  if (bodyName) {
    const exact = list.find((p) => p.body_name === bodyName);
    if (exact) return exact;
  }
  return list[index] ?? null;
}

export function findDeviationHeatmapPath(
  manifest: CompileManifest | null,
  body: BodyFeatures | null,
  verifications: VerificationReport[],
  selectedSetup?: string
): string | null {
  if (!manifest) return null;
  if (selectedSetup && selectedSetup !== 'ALL') {
    const match = verifications.find((v) => v.setup_id === selectedSetup);
    const p = match?.deviation_heatmap_path || match?.independent_3d?.heatmap_path;
    if (p) return p;
  }
  for (const v of verifications) {
    const p = v.deviation_heatmap_path || v.independent_3d?.heatmap_path;
    if (p) return p;
  }
  const files = manifest.artifacts?.files || [];
  const lowerBody = body?.name?.toLowerCase() || '';
  const heatmapFiles = files.filter(
    (f) =>
      f.name.toLowerCase().includes('heatmap') && f.name.toLowerCase().endsWith('.json')
  );
  const found =
    heatmapFiles.find(
      (f) => f.body_name?.toLowerCase() === lowerBody || (lowerBody && f.name.toLowerCase().includes(lowerBody))
    ) || (manifest.assembly.body_count === 1 ? heatmapFiles[0] : undefined);
  return found ? found.url || found.name : null;
}

export function findSetupSheetPaths(
  manifest: CompileManifest | null,
  body: BodyFeatures | null,
  cam: CamResult | null
): { htmlPath: string | null; jsonPath: string | null } {
  if (!manifest) return { htmlPath: null, jsonPath: null };
  let htmlPath: string | null = cam?.setup_sheet_html_path || null;
  let jsonPath: string | null = cam?.setup_sheet_json_path || null;

  const map = manifest.setup_sheet_paths || {};
  const bodyKeys = [body?.name, body?.body_id, cam?.body_name, cam?.body_id].filter(Boolean) as string[];
  for (const k of bodyKeys) {
    const mapped = map[k];
    if (mapped) {
      if (mapped.toLowerCase().endsWith('.html') && !htmlPath) htmlPath = mapped;
      else if (mapped.toLowerCase().endsWith('.json') && !jsonPath) jsonPath = mapped;
    }
  }

  const files = manifest.artifacts?.files || [];
  const lowerBody = body?.name?.toLowerCase() || '';
  if (!htmlPath) {
    const htmlMatch = files.find(
      (f) =>
        f.name.toLowerCase().includes('setup_sheet') &&
        f.name.toLowerCase().endsWith('.html') &&
        (!lowerBody ||
          f.body_name?.toLowerCase() === lowerBody ||
          f.name.toLowerCase().includes(lowerBody) ||
          manifest.assembly.body_count === 1)
    );
    if (htmlMatch) htmlPath = htmlMatch.url || htmlMatch.name;
  }
  if (!jsonPath) {
    const jsonMatch = files.find(
      (f) =>
        f.name.toLowerCase().includes('setup_sheet') &&
        f.name.toLowerCase().endsWith('.json') &&
        (!lowerBody ||
          f.body_name?.toLowerCase() === lowerBody ||
          f.name.toLowerCase().includes(lowerBody) ||
          manifest.assembly.body_count === 1)
    );
    if (jsonMatch) jsonPath = jsonMatch.url || jsonMatch.name;
  }

  return { htmlPath, jsonPath };
}

export function findFaiPlanPath(manifest: CompileManifest | null): string | null {
  if (!manifest) return null;
  if (manifest.fai_plan_path) return manifest.fai_plan_path;
  const files = manifest.artifacts?.files || [];
  const match = files.find(
    (f) => f.name.toLowerCase().includes('fai_plan') && f.name.toLowerCase().endsWith('.json')
  );
  return match ? match.url || match.name : null;
}

export function findStlUrlForBody(
  manifest: CompileManifest | null,
  body: BodyFeatures | null
): string | null {
  if (!manifest || !body) return null;
  const files = manifest.artifacts?.files || [];
  if (body.stl_url) return resolveArtifactUrl(manifest.job_id, body.stl_url, files);
  if (body.stl_path) return resolveArtifactUrl(manifest.job_id, body.stl_path, files);
  if (body.stl_filename) return resolveArtifactUrl(manifest.job_id, body.stl_filename, files);

  const lowerBody = body.name.toLowerCase();
  const stlFiles = files.filter(
    (f) => f.name.toLowerCase().endsWith('.stl') || f.kind === 'stl'
  );
  const match =
    stlFiles.find((f) => f.body_name?.toLowerCase() === lowerBody) ||
    stlFiles.find((f) => f.name.toLowerCase().includes(lowerBody)) ||
    (manifest.assembly.body_count === 1 ? stlFiles[0] : undefined);

  return match ? resolveArtifactUrl(manifest.job_id, match.url || match.name, files) : null;
}

export function findPreviewImagesForBody(
  manifest: CompileManifest | null,
  body: BodyFeatures | null,
  decision: PartPolicyDecision | null
): { multiviewUrl: string | null; drawingUrl: string | null } {
  if (!manifest) return { multiviewUrl: null, drawingUrl: null };
  const files = manifest.artifacts?.files || [];
  const drex = decision?.drex_decision;
  const lowerBody = body?.name?.toLowerCase() || '';

  let multiviewUrl: string | null = null;
  const cadImgPath =
    drex?.image_1_cad_multiview_path ||
    body?.multiview_png_path ||
    body?.render_views?.multiview ||
    Object.values(body?.render_views || {})[0];
  if (cadImgPath) {
    multiviewUrl = resolveArtifactUrl(manifest.job_id, cadImgPath, files);
  } else {
    const imgMatch =
      files.find(
        (f) =>
          /\.(png|jpg|jpeg|webp)$/i.test(f.name) &&
          (f.kind === 'multiview' ||
            f.name.toLowerCase().includes('multiview') ||
            f.name.toLowerCase().includes('cad')) &&
          (!lowerBody || f.name.toLowerCase().includes(lowerBody) || f.body_name?.toLowerCase() === lowerBody)
      ) ||
      files.find(
        (f) =>
          /\.(png|jpg|jpeg|webp)$/i.test(f.name) &&
          (f.kind === 'multiview' || f.name.toLowerCase().includes('multiview'))
      );
    if (imgMatch) multiviewUrl = resolveArtifactUrl(manifest.job_id, imgMatch.url || imgMatch.name, files);
  }

  let drawingUrl: string | null = null;
  if (drex?.image_2_drawing_path) {
    drawingUrl = resolveArtifactUrl(manifest.job_id, drex.image_2_drawing_path, files);
  } else {
    const drawMatch =
      files.find(
        (f) =>
          /\.(png|jpg|jpeg|webp)$/i.test(f.name) &&
          (f.kind === 'drawing' || f.name.toLowerCase().includes('drawing')) &&
          (!lowerBody || f.name.toLowerCase().includes(lowerBody) || f.body_name?.toLowerCase() === lowerBody)
      ) ||
      files.find(
        (f) =>
          /\.(png|jpg|jpeg|webp)$/i.test(f.name) &&
          (f.kind === 'drawing' || f.name.toLowerCase().includes('drawing'))
      );
    if (drawMatch) drawingUrl = resolveArtifactUrl(manifest.job_id, drawMatch.url || drawMatch.name, files);
  }

  return { multiviewUrl, drawingUrl };
}

function classifyMoveKind(
  move: ToolpathMove,
  z0: number,
  z1: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number
): 'rapid' | 'feed' | 'plunge' {
  const mt = (move.move_type || '').toLowerCase();
  const cmd = (move.g_code || '').toUpperCase();

  if (mt === 'rapid' || cmd.includes('G00') || cmd === 'G0') return 'rapid';
  if (
    mt === 'drill_cycle' ||
    mt === 'plunge' ||
    cmd.includes('G81') ||
    cmd.includes('G83') ||
    cmd.includes('G73')
  ) {
    return 'plunge';
  }
  const dz = z1 - z0;
  const dxy = Math.hypot(x1 - x0, y1 - y0);
  if (dz < -0.05 && dxy < 0.05 && (cmd.includes('G01') || cmd === 'G1' || mt === 'linear')) {
    return 'plunge';
  }
  return 'feed';
}

function parseRawGcodeToMoves(
  gcode: string,
  setupName: string,
  defaultDia: number
): NormalizedMove[] {
  const lines = gcode.split(/\r?\n/);
  const result: NormalizedMove[] = [];
  let cx = 0;
  let cy = 0;
  let cz = 25;
  let currentCmd = 'G00';
  let feed = 0;
  let rpm = 0;
  let toolId = 'T1';

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i].replace(/\(.*?\)/g, '').replace(/;.*$/, '').trim();
    if (!raw) continue;

    const gMatches = raw.match(/G0?[0123]|G8[13]|G73/gi);
    if (gMatches && gMatches.length > 0) {
      currentCmd = gMatches[gMatches.length - 1].toUpperCase();
      if (currentCmd.length === 2) currentCmd = `G0${currentCmd[1]}`;
    }
    const tMatch = raw.match(/T(\d+)/i);
    if (tMatch) toolId = `T${tMatch[1]}`;

    const sMatch = raw.match(/S([\d.]+)/i);
    if (sMatch) rpm = parseFloat(sMatch[1]);

    const fMatch = raw.match(/F([\d.]+)/i);
    if (fMatch) feed = parseFloat(fMatch[1]);

    const xMatch = raw.match(/X(-?[\d.]+)/i);
    const yMatch = raw.match(/Y(-?[\d.]+)/i);
    const zMatch = raw.match(/Z(-?[\d.]+)/i);

    if (!xMatch && !yMatch && !zMatch) continue;

    const nx = xMatch ? parseFloat(xMatch[1]) : cx;
    const ny = yMatch ? parseFloat(yMatch[1]) : cy;
    const nz = zMatch ? parseFloat(zMatch[1]) : cz;

    const kind = classifyMoveKind({ g_code: currentCmd }, cz, nz, cx, cy, nx, ny);

    result.push({
      index: result.length,
      lineNo: i + 1,
      cmd: currentCmd,
      kind,
      x0: cx,
      y0: cy,
      z0: cz,
      x1: nx,
      y1: ny,
      z1: nz,
      feed,
      rpm,
      toolId,
      toolDiameterMm: defaultDia,
      setupName,
      mrr: null,
      powerKw: null,
      deflectionMm: null,
    });

    cx = nx;
    cy = ny;
    cz = nz;
  }

  return result;
}

export function extractNormalizedMoves(
  cam: CamResult | null | undefined,
  verifications: VerificationReport[],
  selectedSetupName: string | 'ALL' = 'ALL'
): NormalizedMove[] {
  if (!cam?.setups?.length) return [];

  const physicsByKey = new Map<string, PhysicsSample>();
  const physicsByLine = new Map<number, PhysicsSample>();
  for (const rep of verifications) {
    for (const s of rep.physics_samples || []) {
      if (s.setup_id && s.line_number) {
        physicsByKey.set(`${s.setup_id}:${s.line_number}`, s);
      }
      if (s.line_number) {
        physicsByLine.set(s.line_number, s);
      }
    }
  }

  const out: NormalizedMove[] = [];
  for (const setup of cam.setups as SetupProgram[]) {
    const sName = setup.setup_id || 'OP10';
    const indexedPlanes = setup.indexed_planes || [];
    const isPlaneFilter =
      selectedSetupName !== 'ALL' &&
      selectedSetupName !== sName &&
      indexedPlanes.some((p) => p.plane_id === selectedSetupName);
    if (selectedSetupName !== 'ALL' && sName !== selectedSetupName && !isPlaneFilter) continue;

    const planeMap = new Map(indexedPlanes.map((p) => [p.plane_id, p]));
    const defaultDia = setup.tools_used?.[0]?.diameter_mm || 6.0;
    const defaultTool = setup.tools_used?.[0]?.tool_id || 'T1';

    if (setup.moves && setup.moves.length > 0) {
      let cx = 0;
      let cy = 0;
      let cz = 25;
      for (let i = 0; i < setup.moves.length; i++) {
        const m = setup.moves[i];
        if (m.move_type === 'dwell' || m.move_type === 'tool_change') continue;
        const x1 = m.x ?? cx;
        const y1 = m.y ?? cy;
        const z1 = m.z ?? cz;
        const movePlaneId = m.operation && planeMap.has(m.operation) ? m.operation : undefined;
        if (isPlaneFilter && movePlaneId !== selectedSetupName) {
          cx = x1;
          cy = y1;
          cz = z1;
          continue;
        }
        const planeMeta = movePlaneId ? planeMap.get(movePlaneId) : undefined;
        const lineNo = m.line_number ?? out.length + 1;
        const cmd = (m.g_code || (m.move_type === 'rapid' ? 'G00' : 'G01')).toUpperCase();
        const kind = classifyMoveKind(m, cz, z1, cx, cy, x1, y1);
        const ps = physicsByKey.get(`${sName}:${lineNo}`) || physicsByLine.get(lineNo);

        const isArc =
          (m.move_type === 'arc_cw' || m.move_type === 'arc_ccw' || cmd === 'G02' || cmd === 'G03') &&
          (typeof m.i === 'number' || typeof m.j === 'number');

        if (isArc) {
          const ic = cx + (m.i ?? 0);
          const jc = cy + (m.j ?? 0);
          const r = Math.hypot(cx - ic, cy - jc);
          if (r > 1e-4) {
            const a0 = Math.atan2(cy - jc, cx - ic);
            const a1 = Math.atan2(y1 - jc, x1 - ic);
            const cw = m.move_type === 'arc_cw' || cmd === 'G02';
            let sweep = a1 - a0;
            if (cw) {
              if (sweep >= 0) sweep -= Math.PI * 2;
              if (Math.abs(sweep) < 1e-4) sweep = -Math.PI * 2;
            } else {
              if (sweep <= 0) sweep += Math.PI * 2;
              if (Math.abs(sweep) < 1e-4) sweep = Math.PI * 2;
            }
            const segs = 12;
            let px = cx;
            let py = cy;
            let pz = cz;
            for (let s = 1; s <= segs; s++) {
              const frac = s / segs;
              const ang = a0 + sweep * frac;
              const sx = s === segs ? x1 : ic + r * Math.cos(ang);
              const sy = s === segs ? y1 : jc + r * Math.sin(ang);
              const sz = cz + (z1 - cz) * frac;
              out.push({
                index: out.length,
                lineNo,
                cmd,
                kind,
                x0: px,
                y0: py,
                z0: pz,
                x1: sx,
                y1: sy,
                z1: sz,
                feed: m.feed_mm_min ?? ps?.feed_mm_min ?? 0,
                rpm: m.spindle_rpm ?? ps?.spindle_rpm ?? 0,
                toolId: m.tool_id || defaultTool,
                toolDiameterMm: m.tool_diameter_mm ?? defaultDia,
                setupName: sName,
                mrr: ps?.mrr_cm3_min ?? null,
                powerKw: ps?.spindle_power_kw ?? null,
                deflectionMm: ps?.deflection_mm ?? null,
              });
              px = sx;
              py = sy;
              pz = sz;
            }
            cx = x1;
            cy = y1;
            cz = z1;
            continue;
          }
        }

        out.push({
          index: out.length,
          lineNo,
          cmd,
          kind,
          x0: cx,
          y0: cy,
          z0: cz,
          x1,
          y1,
          z1,
          feed: m.feed_mm_min ?? ps?.feed_mm_min ?? 0,
          rpm: m.spindle_rpm ?? ps?.spindle_rpm ?? 0,
          toolId: m.tool_id || defaultTool,
          toolDiameterMm: m.tool_diameter_mm ?? defaultDia,
          setupName: sName,
          planeId: movePlaneId,
          bDeg: planeMeta?.b_deg,
          cDeg: planeMeta?.c_deg,
          twpCode: planeMeta?.twp_code,
          mrr: ps?.mrr_cm3_min ?? null,
          powerKw: ps?.spindle_power_kw ?? null,
          deflectionMm: ps?.deflection_mm ?? null,
        });

        cx = x1;
        cy = y1;
        cz = z1;
      }
    } else if (setup.gcode_text) {
      const parsed = parseRawGcodeToMoves(setup.gcode_text, sName, defaultDia);
      for (const pm of parsed) {
        const ps = physicsByKey.get(`${sName}:${pm.lineNo}`) || physicsByLine.get(pm.lineNo);
        out.push({
          ...pm,
          index: out.length,
          mrr: ps?.mrr_cm3_min ?? null,
          powerKw: ps?.spindle_power_kw ?? null,
          deflectionMm: ps?.deflection_mm ?? null,
        });
      }
    }
  }
  return out;
}

export function sortProbMap(map?: Record<string, number> | null): Array<{ label: string; probability: number }> {
  if (!map) return [];
  return Object.entries(map)
    .map(([label, probability]) => ({ label, probability: Number(probability) || 0 }))
    .sort((a, b) => b.probability - a.probability);
}

export function aggregateBodyVerifyStatus(reports: VerificationReport[]): 'pass' | 'fail' | 'unknown' {
  if (reports.length === 0) return 'unknown';
  const executable = reports.filter((r) => (r.status || '').toUpperCase() !== 'SKIPPED');
  if (executable.length === 0) return 'unknown';
  return executable.every((r) => r.passed) ? 'pass' : 'fail';
}

export function fmtNum(val: number | undefined | null, decimals = 2): string {
  if (val === undefined || val === null || Number.isNaN(val)) return '—';
  return val.toFixed(decimals);
}

export function fmtCurrency(val: number | undefined | null, decimals = 2): string {
  if (val === undefined || val === null || Number.isNaN(val)) return '—';
  return `$${val.toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })}`;
}

export function resolveCycleTimeSec(
  partQuote: PartQuote | null | undefined,
  cam: CamResult | null | undefined
): number | undefined {
  if (partQuote?.cycle_time_sec !== undefined && partQuote.cycle_time_sec > 0) {
    return partQuote.cycle_time_sec;
  }
  if (cam?.total_cycle_time_sec !== undefined && cam.total_cycle_time_sec > 0) {
    return cam.total_cycle_time_sec;
  }
  return undefined;
}

export function fmtCycle(sec?: number | null): string {
  if (sec === undefined || sec === null || Number.isNaN(sec) || sec <= 0) return '—';
  return `${Math.round(sec)} s`;
}

export function fmtCycleTitle(sec?: number | null): string | undefined {
  if (sec === undefined || sec === null || Number.isNaN(sec) || sec <= 0) return undefined;
  const total = Math.round(sec);
  const mins = Math.floor(total / 60);
  const rem = total % 60;
  return mins > 0 ? `${mins} min ${rem} s` : `${rem} s`;
}

export function flagTopic(s: string): string {
  const lower = s.toLowerCase();
  if (/human dfm escalation/.test(lower)) return 'human-dfm';
  if (/(conflicting|ambiguous).*rfq/.test(lower)) return 'rfq-conflict';
  if (/deep.*narrow.*pocket|deep\/narrow pocket/.test(lower)) return 'deep-pocket';
  const ratioMatch = lower.match(/depth-to-radius ratio\s*([\d.]+)/);
  if (ratioMatch) return `depth-ratio-${ratioMatch[1]}`;
  if (/undercut/.test(lower)) return 'undercut';
  if (/classified.*unmachinable|unmachinable.*classified/.test(lower)) return 'unmachinable-class';
  if (/unspecified or ambiguous material/.test(lower)) return 'material-unspecified';
  if (/tight tolerance/.test(lower)) return 'tol';
  if (/thread|tap\b|^m\d+(\.\d+)?x/.test(lower)) return 'thread';
  if (/surface roughness|\bra\s?\d/.test(lower)) return 'ra';
  return lower
    .replace(/\(p=[^)]*\)/g, '')
    .replace(/[^\w\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function dedupeFlagGroups(groups: string[][]): string[][] {
  const seen = new Set<string>();
  return groups.map((group) => {
    const out: string[] = [];
    for (const raw of group) {
      const trimmed = (raw || '').trim();
      if (!trimmed) continue;
      const topic = flagTopic(trimmed);
      if (seen.has(topic)) continue;
      seen.add(topic);
      out.push(trimmed);
    }
    return out;
  });
}

export function collectBodyDownloads(
  manifest: CompileManifest | null,
  bodyName: string | null
): ArtifactFile[] {
  const files = manifest?.artifacts?.files || [];
  const lowerBody = bodyName?.toLowerCase() || '';

  const result: ArtifactFile[] = [];
  const seen = new Set<string>();

  const pushFile = (name: string, urlOrPath: string, kind: string) => {
    if (!urlOrPath || seen.has(name)) return;
    seen.add(name);
    result.push({ name, url: urlOrPath, kind });
  };

  for (const f of files) {
    const lname = f.name.toLowerCase();
    const isDownloadable =
      lname.endsWith('.nc') ||
      lname.endsWith('.dxf') ||
      lname.endsWith('quote.md') ||
      lname.endsWith('quote.json') ||
      lname.endsWith('fai_plan.json') ||
      lname.includes('setup_sheet') ||
      lname.includes('deviation_heatmap') ||
      lname.endsWith('verification_report.json') ||
      lname.endsWith('dfm_rejection.json');
    if (!isDownloadable) continue;
    if (!lowerBody || f.body_name?.toLowerCase() === lowerBody || lname.includes(lowerBody)) {
      pushFile(f.name, f.url || f.name, f.kind || 'artifact');
    } else if (
      lname === 'quote.md' ||
      lname === 'quote.json' ||
      lname === 'fai_plan.json' ||
      lname === 'verification_report.json' ||
      manifest?.assembly.body_count === 1
    ) {
      pushFile(f.name, f.url || f.name, f.kind || 'artifact');
    }
  }

  // Fallback: synthesize downloads from structured paths if artifacts.files omitted them
  for (const cam of manifest?.cam_results || []) {
    const matchesBody = !lowerBody || cam.body_name.toLowerCase() === lowerBody;
    if (!matchesBody && manifest?.assembly.body_count !== 1) continue;
    for (const setup of cam.setups || []) {
      if (setup.nc_path) {
        const base = setup.nc_path.split('/').pop() || `${cam.body_name}_${setup.setup_id}.nc`;
        pushFile(base, setup.nc_path, 'nc');
      }
      if (setup.dxf_path) {
        const base = setup.dxf_path.split('/').pop() || `${cam.body_name}.dxf`;
        pushFile(base, setup.dxf_path, 'dxf');
      }
    }
    if (cam.dxf_path) {
      const base = cam.dxf_path.split('/').pop() || `${cam.body_name}.dxf`;
      pushFile(base, cam.dxf_path, 'dxf');
    }
    if (cam.setup_sheet_html_path) {
      const base = cam.setup_sheet_html_path.split('/').pop() || `${cam.body_name}_setup_sheet.html`;
      pushFile(base, cam.setup_sheet_html_path, 'setup_sheet_html');
    }
    if (cam.setup_sheet_json_path) {
      const base = cam.setup_sheet_json_path.split('/').pop() || `${cam.body_name}_setup_sheet.json`;
      pushFile(base, cam.setup_sheet_json_path, 'setup_sheet_json');
    }
    if (cam.dfm_rejection?.report_path) {
      const base = cam.dfm_rejection.report_path.split('/').pop() || 'dfm_rejection.json';
      pushFile(base, cam.dfm_rejection.report_path, 'dfm_rejection');
    }
  }
  for (const ver of manifest?.verifications || []) {
    const matchesBody = !lowerBody || ver.body_name.toLowerCase() === lowerBody;
    if (!matchesBody && manifest?.assembly.body_count !== 1) continue;
    if (ver.report_path) {
      const base = ver.report_path.split('/').pop() || 'verification_report.json';
      pushFile(base, ver.report_path, 'verification_report');
    }
    const hm = ver.deviation_heatmap_path || ver.independent_3d?.heatmap_path;
    if (hm) {
      const base = hm.split('/').pop() || 'deviation_heatmap.json';
      pushFile(base, hm, 'deviation_heatmap');
    }
  }
  if (manifest?.fai_plan_path) {
    const base = manifest.fai_plan_path.split('/').pop() || 'fai_plan.json';
    pushFile(base, manifest.fai_plan_path, 'fai_plan');
  }
  if (manifest?.quote?.quote_md_path) {
    const base = manifest.quote.quote_md_path.split('/').pop() || 'quote.md';
    pushFile(base, manifest.quote.quote_md_path, 'quote_md');
  }
  if (manifest?.quote?.quote_json_path) {
    const base = manifest.quote.quote_json_path.split('/').pop() || 'quote.json';
    pushFile(base, manifest.quote.quote_json_path, 'quote_json');
  }

  return result;
}
