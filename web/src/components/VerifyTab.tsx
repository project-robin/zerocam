import React, { useMemo, useState } from 'react';
import type {
  PartPolicyDecision,
  PhysicsSample,
  VerificationReport,
} from '../types/manifest';
import type { NormalizedMove } from '../utils/manifestHelpers';
import { fmtCurrency, fmtNum } from '../utils/manifestHelpers';

interface VerifyTabProps {
  decision: PartPolicyDecision | null;
  verifications: VerificationReport[];
  moves: NormalizedMove[];
  activeMoveIndex: number;
  onSelectMoveIndex: (idx: number) => void;
  showHeatmap: boolean;
  hasHeatmap: boolean;
  onToggleHeatmap: () => void;
}

interface ChartConfig {
  id: string;
  title: string;
  unit: string;
  color: string;
  limitValue?: number;
  limitLabel?: string;
  getValue: (s: PhysicsSample) => number;
}

const SyncSvgChart: React.FC<{
  samples: PhysicsSample[];
  config: ChartConfig;
  activeSampleIdx: number;
  onHoverIdx: (sampleIdx: number) => void;
}> = ({ samples, config, activeSampleIdx, onHoverIdx }) => {
  const width = 380;
  const height = 74;
  const padL = 36;
  const padR = 8;
  const padT = 8;
  const padB = 14;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const values = samples.map((s) => config.getValue(s));
  const maxData = values.length ? Math.max(...values) : 1;
  const yMax = Math.max(
    config.limitValue ? config.limitValue * 1.15 : 0,
    maxData * 1.12,
    0.001
  );

  const points = samples
    .map((_, i) => {
      const x = padL + (samples.length <= 1 ? innerW * 0.5 : (i / (samples.length - 1)) * innerW);
      const y = padT + innerH - (values[i] / yMax) * innerH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const areaPoints =
    samples.length > 0
      ? `${padL},${padT + innerH} ${points} ${padL + innerW},${padT + innerH}`
      : '';

  const cursorX =
    samples.length > 0
      ? padL +
        (samples.length <= 1
          ? innerW * 0.5
          : (Math.min(activeSampleIdx, samples.length - 1) / (samples.length - 1)) * innerW)
      : padL;

  const activeVal = values[Math.min(activeSampleIdx, values.length - 1)];

  const limitY =
    config.limitValue !== undefined
      ? padT + innerH - (config.limitValue / yMax) * innerH
      : null;

  const handlePointer = (e: React.MouseEvent<SVGSVGElement>) => {
    if (samples.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width - padL;
    const norm = Math.max(0, Math.min(1, relX / innerW));
    const idx = Math.round(norm * (samples.length - 1));
    onHoverIdx(idx);
  };

  return (
    <div style={{ marginBottom: 10 }}>
      <div className="row-between" style={{ marginBottom: 4 }}>
        <span className="kv-label">{config.title}</span>
        <span style={{ fontSize: 'var(--fs-12)', fontWeight: 700, color: config.color }}>
          {activeVal !== undefined
            ? `${fmtNum(activeVal, config.unit === 'mm' ? 4 : 2)} ${config.unit}`
            : '—'}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{
          width: '100%',
          height: 76,
          background: 'var(--surface-subtle)',
          border: '1px solid var(--border)',
          borderRadius: 6,
          display: 'block',
          cursor: 'crosshair',
        }}
        onMouseMove={handlePointer}
        onClick={handlePointer}
      >
        <line x1={padL} y1={padT} x2={width - padR} y2={padT} stroke="var(--border)" strokeWidth="1" />
        <line
          x1={padL}
          y1={padT + innerH * 0.5}
          x2={width - padR}
          y2={padT + innerH * 0.5}
          stroke="var(--border)"
          strokeWidth="1"
        />
        <line
          x1={padL}
          y1={padT + innerH}
          x2={width - padR}
          y2={padT + innerH}
          stroke="var(--border-strong)"
          strokeWidth="1"
        />

        <text
          x={padL - 4}
          y={padT + 6}
          textAnchor="end"
          fill="var(--ink-3)"
          fontSize="8.5"
          fontFamily="var(--font-ui)"
        >
          {yMax < 0.1 ? yMax.toFixed(3) : yMax.toFixed(1)}
        </text>
        <text
          x={padL - 4}
          y={padT + innerH}
          textAnchor="end"
          fill="var(--ink-3)"
          fontSize="8.5"
          fontFamily="var(--font-ui)"
        >
          0
        </text>

        {limitY !== null && limitY >= padT && limitY <= padT + innerH && (
          <>
            <line
              x1={padL}
              y1={limitY}
              x2={width - padR}
              y2={limitY}
              stroke="var(--bad)"
              strokeWidth="1"
              strokeDasharray="3,3"
            />
            {config.limitLabel && (
              <text
                x={width - padR - 2}
                y={limitY < padT + 13 ? limitY + 10 : limitY - 4}
                textAnchor="end"
                fill="var(--bad)"
                fontSize="8"
                fontFamily="var(--font-ui)"
                fontWeight="600"
              >
                {config.limitLabel}
              </text>
            )}
          </>
        )}

        {samples.length > 0 && (
          <>
            <polygon points={areaPoints} fill={config.color} fillOpacity="0.14" />
            <polyline fill="none" stroke={config.color} strokeWidth="1.75" points={points} />
            <line
              x1={cursorX}
              y1={padT}
              x2={cursorX}
              y2={padT + innerH}
              stroke="var(--brand)"
              strokeWidth="1.25"
            />
          </>
        )}
      </svg>
    </div>
  );
};

export const VerifyTab: React.FC<VerifyTabProps> = ({
  decision,
  verifications,
  moves,
  activeMoveIndex,
  onSelectMoveIndex,
  showHeatmap,
  hasHeatmap,
  onToggleHeatmap,
}) => {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [copiedHash, setCopiedHash] = useState(false);

  const activeReport =
    verifications[Math.min(selectedIdx, Math.max(0, verifications.length - 1))] || null;
  const samples = activeReport?.physics_samples || [];
  const activeMove = moves[activeMoveIndex];
  const redesignRecs = decision?.redesign_recommendations || [];

  const activeSampleIdx = useMemo(() => {
    if (samples.length === 0) return 0;
    if (activeMove) {
      const byLine = samples.findIndex((s) => s.line_number === activeMove.lineNo);
      if (byLine >= 0) return byLine;
    }
    return Math.min(activeMoveIndex, samples.length - 1);
  }, [samples, activeMove, activeMoveIndex]);

  if (!activeReport) {
    return (
      <div data-testid="verify-tab">
        {redesignRecs.length > 0 ? (
          <div className="inspector-section" data-testid="verify-dfm-savings">
            <div className="section-title-row">
              <span className="section-title">No toolpath to verify</span>
              <span className="status-pill is-bad">Redesign needed</span>
            </div>
            <div className="savings-card-list">
              {redesignRecs.map((rec, idx) => (
                <div key={`${rec.feature_id || idx}`} className="dfm-savings-card">
                  <div className="row-between" style={{ marginBottom: 4 }}>
                    <span style={{ fontWeight: 700, color: 'var(--ink)' }}>{rec.issue}</span>
                    {rec.estimated_savings_usd_per_unit !== undefined &&
                      rec.estimated_savings_usd_per_unit > 0 && (
                        <span className="savings-pill">
                          -{fmtCurrency(rec.estimated_savings_usd_per_unit, 2)}/unit
                        </span>
                      )}
                  </div>
                  <div style={{ fontSize: 'var(--fs-13)', color: 'var(--ink-2)' }}>
                    {rec.recommended_change}
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <div className="empty-state" style={{ padding: '16px' }}>
            Select a machined part on the left to inspect its 3D collision proof, surface accuracy, and cutting physics.
          </div>
        )}
      </div>
    );
  }

  const issues = activeReport.issues || [];
  const rapidCount =
    activeReport.rapid_collision_count ??
    issues.filter((i) => i.code === 'RAPID_COLLISION').length;
  const fixtureCount =
    activeReport.fixture_collision_count ??
    issues.filter((i) => i.code === 'FIXTURE_COLLISION').length;
  const gougeCount =
    activeReport.gouge_voxel_count ??
    issues.filter((i) => i.code === 'PART_GOUGE').length;
  const physicsCount =
    activeReport.physics_violation_count ??
    issues.filter((i) =>
      ['SPINDLE_OVERLOAD', 'TOOL_DEFLECTION_EXCEEDED', 'RPM_EXCEEDED'].includes(i.code)
    ).length;

  const completeness =
    activeReport.target_completeness_pct ?? activeReport.removal_completeness_pct;

  const proofHash = activeReport.certificate_hash;
  const repairAttempts = activeReport.repair_attempts || [];
  const indep3d = activeReport.independent_3d;

  const charts: ChartConfig[] = [
    {
      id: 'mrr',
      title: 'Material removal rate (MRR)',
      unit: 'cm³/min',
      color: '#137A4B',
      getValue: (s) => s.mrr_cm3_min ?? 0,
    },
    {
      id: 'power',
      title: 'Spindle power',
      unit: 'kW',
      color: '#0E6BA8',
      limitValue: 11.0,
      limitLabel: 'Max 11.0 kW',
      getValue: (s) => s.spindle_power_kw ?? 0,
    },
    {
      id: 'deflection',
      title: 'Tool deflection',
      unit: 'mm',
      color: '#C87600',
      limitValue: samples[0]?.deflection_limit_mm ?? 0.05,
      limitLabel: `Limit ${(samples[0]?.deflection_limit_mm ?? 0.05).toFixed(3)} mm`,
      getValue: (s) => s.deflection_mm ?? 0,
    },
  ];

  const handleSampleHover = (sampleIdx: number) => {
    const sample = samples[sampleIdx];
    if (!sample) return;
    if (sample.line_number && moves.length > 0) {
      const mIdx = moves.findIndex((m) => m.lineNo === sample.line_number);
      if (mIdx >= 0) {
        onSelectMoveIndex(mIdx);
        return;
      }
    }
    onSelectMoveIndex(Math.min(sampleIdx, Math.max(0, moves.length - 1)));
  };

  return (
    <div data-testid="verify-tab">
      {verifications.length > 1 && (
        <div className="inspector-section" style={{ paddingTop: 10, paddingBottom: 10 }}>
          <div className="segmented-group">
            {verifications.map((rep, idx) => (
              <button
                key={`${rep.setup_id || idx}`}
                type="button"
                className={`seg-btn ${idx === selectedIdx ? 'is-active' : ''}`}
                onClick={() => setSelectedIdx(idx)}
              >
                {rep.setup_id || `Setup ${idx + 1}`} ({rep.passed ? 'Pass' : 'Fail'})
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Independent 3D Geometry Deviation Verification */}
      {indep3d && (
        <div className="inspector-section" data-testid="independent-3d-section">
          <div className="section-title-row">
            <span className="section-title">3D surface accuracy</span>
            <span className={`status-pill ${indep3d.passed ? 'is-ok' : 'is-bad'}`}>
              {indep3d.passed ? 'Within tolerance' : 'Out of tolerance'}
            </span>
          </div>

          <div className="kv-grid kv-grid-3" style={{ marginBottom: 10 }}>
            <div className="kv-item">
              <span className="kv-label">Max gouge</span>
              <span
                className="kv-value"
                style={{
                  color:
                    indep3d.max_gouge_depth_mm > (indep3d.tolerance_limit_mm ?? 0.05)
                      ? 'var(--bad)'
                      : 'var(--ok)',
                }}
              >
                {fmtNum(indep3d.max_gouge_depth_mm, 3)} mm
              </span>
            </div>
            <div className="kv-item">
              <span className="kv-label">95th pct deviation</span>
              <span className="kv-value">{fmtNum(indep3d.p95_surface_deviation_mm, 3)} mm</span>
            </div>
            <div className="kv-item">
              <span className="kv-label">Max excess stock</span>
              <span className="kv-value" style={{ color: 'var(--brand)' }}>
                {fmtNum(indep3d.max_undercut_excess_mm, 3)} mm
              </span>
            </div>
          </div>

          <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
            <span className="section-meta">
              {indep3d.camotics_used ? 'CAMotics + ' : ''}
              {indep3d.backend || 'swept_brep_kdtree'}
              {indep3d.sampled_points ? `, ${indep3d.sampled_points.toLocaleString()} pts` : ''}
              {indep3d.tolerance_limit_mm !== undefined
                ? `, ±${fmtNum(indep3d.tolerance_limit_mm, 3)} mm`
                : ''}
            </span>
            {hasHeatmap && (
              <button
                type="button"
                className={`cad-btn cad-btn-sm ${showHeatmap ? 'cad-btn-primary' : ''}`}
                onClick={onToggleHeatmap}
              >
                {showHeatmap ? 'Hide deviation map' : 'Show deviation map'}
              </button>
            )}
          </div>

          {indep3d.summary && (
            <div
              style={{
                marginTop: 8,
                fontSize: 'var(--fs-13)',
                color: 'var(--ink-2)',
                lineHeight: 1.45,
              }}
            >
              {indep3d.summary}
            </div>
          )}
        </div>
      )}

      {/* Voxel & Collision Summary */}
      <div className="inspector-section">
        <div className="section-title-row">
          <span className="section-title">Safety &amp; collision check</span>
          <span
            className={`status-pill ${
              activeReport.passed
                ? 'is-ok'
                : activeReport.status === 'SKIPPED'
                  ? 'is-muted'
                  : 'is-bad'
            }`}
          >
            {activeReport.status === 'SKIPPED'
              ? 'Skipped'
              : activeReport.passed
                ? 'Verified safe'
                : 'Issues found'}
          </span>
        </div>

        <div className="kv-grid" style={{ marginBottom: 12 }}>
          <div className="kv-item">
            <span className="kv-label">Material removed</span>
            <span
              className="kv-value"
              style={{
                fontSize: 'var(--fs-22)',
                fontWeight: 700,
                color:
                  completeness !== undefined && completeness >= 95
                    ? 'var(--ok)'
                    : 'var(--warn)',
              }}
            >
              {completeness !== undefined ? `${fmtNum(completeness, 2)}%` : '—'}
            </span>
          </div>
          <div className="kv-item">
            <span className="kv-label">Gouge volume / grid</span>
            <span className="kv-value">
              {fmtNum(activeReport.gouge_volume_mm3 ?? 0, 2)} mm³ ({fmtNum(activeReport.voxel_resolution_mm, 2)} mm)
            </span>
          </div>
        </div>

        <div className="counter-strip">
          {[
            { label: 'Rapid', count: rapidCount },
            { label: 'Fixture', count: fixtureCount },
            { label: 'Gouge', count: gougeCount },
            { label: 'Physics', count: physicsCount },
          ].map((item) => (
            <div
              key={item.label}
              className={`counter-cell ${item.count > 0 ? 'is-alert' : ''}`}
            >
              <div className="kv-label">{item.label}</div>
              <div
                className="counter-num"
                style={{
                  color: item.count > 0 ? 'var(--bad)' : 'var(--ok)',
                }}
              >
                {item.count}
              </div>
            </div>
          ))}
        </div>

        {proofHash && (
          <div
            style={{
              marginTop: 12,
              padding: '8px 10px',
              background: 'var(--surface-subtle)',
              border: '1px solid var(--border)',
              borderRadius: 6,
            }}
          >
            <div className="row-between" style={{ marginBottom: 4 }}>
              <span className="kv-label">Verification certificate (SHA-256)</span>
              <button
                type="button"
                className="cad-btn cad-btn-ghost cad-btn-sm"
                style={{ height: 22, padding: '0 6px', color: 'var(--brand)' }}
                onClick={() => {
                  navigator.clipboard?.writeText(proofHash);
                  setCopiedHash(true);
                  setTimeout(() => setCopiedHash(false), 1500);
                }}
              >
                {copiedHash ? 'Copied' : 'Copy'}
              </button>
            </div>
            <div
              className="mono"
              style={{
                fontSize: 'var(--fs-12)',
                color: 'var(--ink)',
                wordBreak: 'break-all',
              }}
            >
              {proofHash}
            </div>
          </div>
        )}
      </div>

      {/* Synchronized SVG Physics Charts */}
      <div className="inspector-section">
        <div className="section-title-row">
          <span className="section-title">Cutting physics</span>
          <span className="section-meta">{samples.length} samples, hover to scrub 3D</span>
        </div>
        {samples.length > 0 ? (
          charts.map((cfg) => (
            <SyncSvgChart
              key={cfg.id}
              samples={samples}
              config={cfg}
              activeSampleIdx={activeSampleIdx}
              onHoverIdx={handleSampleHover}
            />
          ))
        ) : (
          <div className="empty-state">
            No cutting physics samples were recorded for this setup.
          </div>
        )}
      </div>

      {/* Auto-Repair Iteration Log */}
      <div className="inspector-section">
        <div className="section-title-row">
          <span className="section-title">Auto-repair history</span>
          <span className="section-meta">
            {activeReport.repair_iterations_used ?? repairAttempts.length} iterations
          </span>
        </div>
        {repairAttempts.length > 0 ? (
          <div className="table-scroll">
            <table className="cad-table">
              <thead>
                <tr>
                  <th>Iter</th>
                  <th>Before → After</th>
                  <th>Actions taken</th>
                </tr>
              </thead>
              <tbody>
                {repairAttempts.map((r, idx) => (
                  <tr key={`${r.iteration}-${idx}`}>
                    <td>#{r.iteration}</td>
                    <td>
                      {r.issues_before?.length ?? 0} → {r.issues_after?.length ?? 0}
                    </td>
                    <td style={{ whiteSpace: 'normal' }}>
                      {r.actions_taken?.join('; ') || (r.passed_after ? 'Pass' : 'Unresolved')}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-state">
            Passed on initial check with zero repairs needed.
          </div>
        )}
      </div>

      {/* Verification Issues */}
      {issues.length > 0 && (
        <div className="inspector-section">
          <div className="section-title-row">
            <span className="section-title">Detected issues</span>
            <span className="status-pill is-bad">{issues.length}</span>
          </div>
          <div className="table-scroll">
            <table className="cad-table cad-table-clickable">
              <thead>
                <tr>
                  <th>Code</th>
                  <th>Line</th>
                  <th>Details</th>
                </tr>
              </thead>
              <tbody>
                {issues.slice(0, 30).map((iss, idx) => (
                  <tr
                    key={`${iss.code}-${idx}`}
                    onClick={() => {
                      if (iss.line_number && moves.length > 0) {
                        const mIdx = moves.findIndex((m) => m.lineNo === iss.line_number);
                        if (mIdx >= 0) onSelectMoveIndex(mIdx);
                      }
                    }}
                  >
                    <td className="mono" style={{ color: 'var(--bad)', fontWeight: 600 }}>
                      {iss.code}
                    </td>
                    <td>{iss.line_number ?? '—'}</td>
                    <td style={{ whiteSpace: 'normal' }}>{iss.message}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
