import React, { useEffect, useMemo, useState } from 'react';
import { fetchSetupSheetJson, resolveArtifactUrl } from '../api/client';
import type {
  BodyFeatures,
  CamResult,
  CompileManifest,
  PartPolicyDecision,
  PartQuote,
  SetupSheetData,
  SetupSheetSetupEntry,
  SetupSheetToolEntry,
  VerificationReport,
} from '../types/manifest';
import {
  findSetupSheetPaths,
  fmtCycle,
  fmtCycleTitle,
  fmtNum,
  getStockBBox,
  isCotsDecision,
  normalizeBBox,
  resolveCycleTimeSec,
} from '../utils/manifestHelpers';

interface SetupSheetTabProps {
  manifest: CompileManifest | null;
  body: BodyFeatures | null;
  decision: PartPolicyDecision | null;
  cam: CamResult | null;
  partQuote?: PartQuote | null;
  verifications: VerificationReport[];
  selectedSetup: string;
  onSelectSetup?: (setupId: string) => void;
}

function formatBillet(
  raw:
    | { dx?: number; dy?: number; dz?: number; label?: string }
    | [number, number, number]
    | string
    | undefined,
  fallbackBBox?: { dx: number; dy: number; dz: number }
): string {
  if (typeof raw === 'string' && raw.trim()) return raw;
  if (Array.isArray(raw) && raw.length === 3) {
    return `${fmtNum(raw[0], 1)} × ${fmtNum(raw[1], 1)} × ${fmtNum(raw[2], 1)} mm`;
  }
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    if (raw.label && raw.label.trim()) return raw.label;
    const dx = raw.dx;
    const dy = raw.dy;
    const dz = raw.dz;
    if (dx !== undefined && dy !== undefined && dz !== undefined) {
      return `${fmtNum(dx, 1)} × ${fmtNum(dy, 1)} × ${fmtNum(dz, 1)} mm`;
    }
  }
  if (fallbackBBox) {
    return `${fmtNum(fallbackBBox.dx, 1)} × ${fmtNum(fallbackBBox.dy, 1)} × ${fmtNum(fallbackBBox.dz, 1)} mm`;
  }
  return '—';
}

export const SetupSheetTab: React.FC<SetupSheetTabProps> = ({
  manifest,
  body,
  decision,
  cam,
  partQuote,
  verifications,
  selectedSetup,
  onSelectSetup,
}) => {
  const [sheetData, setSheetData] = useState<SetupSheetData | null>(null);
  const [loading, setLoading] = useState(false);

  const files = manifest?.artifacts?.files || [];
  const { htmlPath, jsonPath } = useMemo(
    () => findSetupSheetPaths(manifest, body, cam),
    [manifest, body, cam]
  );

  useEffect(() => {
    setSheetData(null);
    if (!manifest || !jsonPath) return;
    const controller = new AbortController();
    setLoading(true);
    fetchSetupSheetJson(manifest.job_id, jsonPath, files, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          setSheetData(data);
        }
      })
      .catch(() => {
        // Fall back to structured CamResult setup metadata
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });
    return () => controller.abort();
  }, [manifest?.job_id, jsonPath]);

  if (!manifest || !body) {
    return (
      <div className="empty-state" style={{ padding: '16px' }}>
        Select a machined part on the left to inspect its setup sheet, work offsets, stock billet size, and cutting tools.
      </div>
    );
  }

  if (isCotsDecision(decision)) {
    return (
      <div className="inspector-section" data-testid="setup-sheet-tab">
        <div className="section-title-row">
          <span className="section-title">Shop setup sheet</span>
          <span className="status-pill is-cots">Buy COTS</span>
        </div>
        <div className="empty-state">
          This is an off-the-shelf purchased part, so no CNC machine setup or raw stock is needed. Order it from Purchased hardware in Quote &amp; Files.
        </div>
      </div>
    );
  }

  if (cam?.dfm_rejection?.rejected || decision?.is_machinable === false) {
    return (
      <div className="inspector-section" data-testid="setup-sheet-tab">
        <div className="section-title-row">
          <span className="section-title">Shop setup sheet</span>
          <span className="status-pill is-bad">Redesign needed</span>
        </div>
        <div className="empty-state">
          No 3-axis setup sheet was generated because this part cannot be machined as designed. See Redesign savings in the Overview tab.
        </div>
      </div>
    );
  }

  const setupsList: SetupSheetSetupEntry[] = useMemo(() => {
    if (sheetData?.setups && sheetData.setups.length > 0) {
      return sheetData.setups;
    }
    const camSetups = cam?.setups || [];
    return camSetups.map((s, idx) => {
      const rep = verifications.find((v) => v.setup_id === s.setup_id) || verifications[idx];
      const samples = rep?.physics_samples || [];
      const tools: SetupSheetToolEntry[] = (s.tools_used || []).map((t, tIdx) => {
        const toolSamples = samples.filter(
          (ps) => ps.tool_id === t.tool_id || (t.diameter_mm && Math.abs((ps.tool_diameter_mm ?? 0) - t.diameter_mm) < 0.05)
        );
        const peakPower = toolSamples.length
          ? Math.max(...toolSamples.map((ps) => ps.spindle_power_kw ?? 0))
          : undefined;
        const peakDefl = toolSamples.length
          ? Math.max(...toolSamples.map((ps) => ps.deflection_mm ?? 0))
          : undefined;
        return {
          tool_number: t.tool_number ?? tIdx + 1,
          tool_id: t.tool_id,
          name: t.name,
          diameter_mm: t.diameter_mm,
          flute_length_mm: t.flute_length_mm,
          stickout_mm: t.stickout_mm,
          max_rpm: t.max_rpm,
          peak_power_kw: peakPower,
          peak_deflection_mm: peakDefl,
        };
      });

      const stock = s.stock_bbox ? normalizeBBox(s.stock_bbox) : getStockBBox(body, cam, s.setup_id);
      return {
        setup_id: s.setup_id || `OP${(idx + 1) * 10}`,
        wcs: s.wcs || s.work_offset || `G${54 + idx}`,
        work_offset: s.work_offset || s.wcs || `G${54 + idx}`,
        orientation_axis: s.orientation_axis || '+Z',
        jaw_orientation: s.jaw_orientation || `Face ${s.orientation_axis || '+Z'} up in vise`,
        post_processor: s.post_processor || cam?.post_processor || manifest.post_processor || 'fanuc',
        estimated_cycle_time_sec: s.estimated_cycle_time_sec,
        stock_size_mm: { dx: stock.dx, dy: stock.dy, dz: stock.dz },
        tools,
      };
    });
  }, [sheetData, cam, verifications, body, manifest.post_processor]);

  const htmlHref = htmlPath ? resolveArtifactUrl(manifest.job_id, htmlPath, files) : null;
  const fallbackStock = getStockBBox(body, cam);
  const postDialect = (
    sheetData?.post_processor ||
    cam?.post_processor ||
    manifest.post_processor ||
    'fanuc'
  ).toUpperCase();
  const canonicalCycleSec = resolveCycleTimeSec(partQuote, cam);
  const totalCycleSec = canonicalCycleSec ?? sheetData?.total_cycle_time_sec;

  return (
    <div data-testid="setup-sheet-tab">
      <div className="inspector-section">
        <div className="row-between" style={{ marginBottom: 12 }}>
          <div>
            <div className="section-title">Shop setup sheet</div>
            <div style={{ fontSize: 'var(--fs-12)', color: 'var(--ink-2)', marginTop: 2 }}>
              {setupsList.length} setup{setupsList.length === 1 ? '' : 's'}, controller{' '}
              <strong style={{ color: 'var(--brand)' }}>{postDialect}</strong>
              {loading ? ', loading details...' : ''}
            </div>
          </div>

          {htmlHref && (
            <a
              href={htmlHref}
              target="_blank"
              rel="noopener noreferrer"
              className="cad-btn cad-btn-primary cad-btn-sm"
              data-testid="open-setup-sheet-html"
            >
              Open setup sheet
            </a>
          )}
        </div>

        <div className="kv-grid kv-grid-3">
          <div className="kv-item">
            <span className="kv-label">Material</span>
            <span className="kv-value">
              {sheetData?.material_id || decision?.material_id || cam?.material_id || '—'}
            </span>
          </div>
          <div className="kv-item">
            <span className="kv-label">Billet cut size</span>
            <span className="kv-value">
              {formatBillet(
                sheetData?.billet_dimensions_mm || sheetData?.billet_mm || sheetData?.stock_size_mm,
                fallbackStock
              )}
            </span>
          </div>
          <div className="kv-item">
            <span className="kv-label">Total cycle</span>
            <span className="kv-value" title={fmtCycleTitle(totalCycleSec)}>
              {fmtCycle(totalCycleSec)}
            </span>
          </div>
        </div>
      </div>

      {setupsList.length === 0 ? (
        <div className="inspector-section">
          <div className="empty-state">No machine setups were generated for this part.</div>
        </div>
      ) : (
        setupsList.map((s, idx) => {
          const wcs = s.wcs || s.work_offset || `G${54 + idx}`;
          const cycleSec =
            setupsList.length === 1 && canonicalCycleSec !== undefined
              ? canonicalCycleSec
              : (s.estimated_cycle_time_sec ?? s.cycle_time_sec);
          const tools = s.tools || s.tool_table || [];
          const isFocused = selectedSetup === s.setup_id;
          const billetStr = formatBillet(
            s.billet_dimensions_mm || s.billet_mm || s.stock_size_mm,
            s.stock_bbox ? normalizeBBox(s.stock_bbox) : fallbackStock
          );

          return (
            <div
              key={`${s.setup_id}-${idx}`}
              className={`inspector-section ${isFocused ? 'setup-card-focused' : ''}`}
              data-testid={`setup-card-${s.setup_id}`}
            >
              <div className="section-title-row">
                <div className="row-wrap" style={{ gap: 8 }}>
                  <span className="section-title mono">{s.setup_id}</span>
                  <span className="wcs-pill mono">{wcs}</span>
                  {s.orientation_axis && (
                    <span className="section-meta">Axis {s.orientation_axis}</span>
                  )}
                </div>
                {onSelectSetup && setupsList.length > 1 && (
                  <button
                    type="button"
                    className={`cad-btn cad-btn-sm ${isFocused ? 'cad-btn-primary' : ''}`}
                    onClick={() => onSelectSetup(isFocused ? 'ALL' : s.setup_id)}
                  >
                    {isFocused ? 'Showing in 3D' : 'Focus 3D'}
                  </button>
                )}
              </div>

              <div className="kv-grid" style={{ marginBottom: 10 }}>
                <div className="kv-item">
                  <span className="kv-label">Clamping orientation</span>
                  <span className="kv-value" style={{ whiteSpace: 'normal' }}>
                    {s.jaw_orientation || `Top face up (${s.orientation_axis || '+Z'})`}
                  </span>
                </div>
                <div className="kv-item">
                  <span className="kv-label">Billet and cycle time</span>
                  <span className="kv-value" title={fmtCycleTitle(cycleSec)}>
                    {billetStr}
                    {cycleSec !== undefined && cycleSec > 0 ? `, ${fmtCycle(cycleSec)}` : ''}
                  </span>
                </div>
              </div>

              {tools.length > 0 ? (
                <div className="table-scroll">
                  <table className="cad-table">
                    <thead>
                      <tr>
                        <th>Tool</th>
                        <th>Description</th>
                        <th className="num">Dia (mm)</th>
                        <th className="num">Stickout</th>
                        <th className="num">Peak kW</th>
                      </tr>
                    </thead>
                    <tbody>
                      {tools.map((tool, tIdx) => {
                        const peakKw = tool.peak_power_kw ?? tool.peak_spindle_power_kw;
                        const stickout = tool.min_stickout_mm ?? tool.stickout_mm;
                        return (
                          <tr key={`${tool.tool_code || tool.tool_id || tIdx}`}>
                            <td className="mono" style={{ color: 'var(--brand)', fontWeight: 600 }}>
                              {tool.tool_code || `T${tool.tool_number ?? tIdx + 1}`}
                            </td>
                            <td style={{ whiteSpace: 'normal' }}>
                              {tool.description || tool.name || tool.tool_id || 'Cutter'}
                            </td>
                            <td className="num">{fmtNum(tool.diameter_mm, 2)}</td>
                            <td className="num">
                              {stickout !== undefined ? `${fmtNum(stickout, 0)} mm` : '—'}
                            </td>
                            <td className="num">
                              {peakKw !== undefined ? `${fmtNum(peakKw, 2)}` : '—'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="empty-state">No rotary tools recorded for this setup.</div>
              )}
              {(cam?.setups?.[idx]?.indexed_planes?.length ?? 0) > 0 && (
                <div style={{ marginTop: 12 }}>
                  <div className="kv-label" style={{ marginBottom: 6 }}>
                    3+2 Indexed Planes (1 Clamping · Haas UMC-750 B[-35°..+120°] / Fanuc G68.2)
                  </div>
                  <div className="table-scroll">
                    <table className="cad-table">
                      <thead>
                        <tr>
                          <th>Plane</th>
                          <th className="num">B (deg)</th>
                          <th className="num">C (deg)</th>
                          <th>TWP</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(cam?.setups?.[idx]?.indexed_planes || []).map((pl) => (
                          <tr
                            key={pl.plane_id}
                            onClick={() => onSelectSetup?.(pl.plane_id)}
                            style={{ cursor: onSelectSetup ? 'pointer' : undefined }}
                          >
                            <td className="mono" style={{ fontWeight: 600 }}>
                              {pl.plane_id}
                            </td>
                            <td className="num mono">{fmtNum(pl.b_deg, 1)}°</td>
                            <td className="num mono">{fmtNum(pl.c_deg, 1)}°</td>
                            <td className="mono">{pl.twp_code || 'G54'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          );
        })
      )}
    </div>
  );
};
