import React, { useEffect, useState } from 'react';
import type {
  BodyFeatures,
  CompileManifest,
  PartPolicyDecision,
} from '../types/manifest';
import {
  dedupeFlagGroups,
  findPreviewImagesForBody,
  fmtCurrency,
  fmtNum,
  formatCotsCategory,
  isCotsDecision,
  sortProbMap,
} from '../utils/manifestHelpers';

interface DrexTabProps {
  manifest: CompileManifest | null;
  body: BodyFeatures | null;
  decision: PartPolicyDecision | null;
}

const NOUL_DISPLAY_LABELS: Record<string, string> = {
  has_image_tight_tolerance: 'Tight tolerance',
  has_thread_or_tap_callout: 'Thread / tap',
  has_surface_roughness_callout: 'Surface roughness',
  has_deep_narrow_pocket_risk: 'Deep pocket risk',
  has_conflicting_rfq_requirements: 'RFQ conflict',
  requires_human_dfm_escalation: 'DFM escalation',
  cots_hardware: 'COTS hardware',
};

const CHOICE_DISPLAY_LABELS: Record<string, string> = {
  cnc_3axis_mill: '3-Axis CNC Mill',
  cnc_2axis_lathe: '2-Axis CNC Lathe',
  cnc_mill_turn: 'CNC Mill-Turn',
  laser_sheet_metal: 'Laser Sheet Metal',
  unmachinable_requires_5axis_or_edm: 'Needs 5-Axis or EDM',
  cots_purchased: 'Purchased Off-the-Shelf',
  al_6061: '6061-T6 Aluminum',
  al_7075: '7075-T6 Aluminum',
  ss_304: '304 Stainless',
  ss_316: '316 Stainless',
  mild_steel_1018: '1018 Mild Steel',
  brass_360: '360 Brass',
  delrin_pom: 'Delrin / POM',
  unspecified: 'Unspecified',
  as_machined: 'As Machined',
  anodize_clear: 'Clear Anodize',
  anodize_black: 'Black Anodize',
  bead_blast: 'Bead Blast',
  zinc_plate: 'Zinc Plate',
};

function formatNoulLabel(raw: string): string {
  if (NOUL_DISPLAY_LABELS[raw.toLowerCase()]) {
    return NOUL_DISPLAY_LABELS[raw.toLowerCase()];
  }
  const clean = raw.replace(/_/g, ' ').trim();
  return clean.charAt(0).toUpperCase() + clean.slice(1).toLowerCase();
}

function formatChoiceLabel(raw: string): string {
  const mapped = CHOICE_DISPLAY_LABELS[raw.toLowerCase()];
  if (mapped) return mapped;
  const tierMatch = raw.match(/^(\d+)\s*[-–:]\s*(.+)$/);
  if (tierMatch) {
    const [, idx, desc] = tierMatch;
    const head = desc.split(/[;(]/)[0].trim();
    const compact = head.length > 24 ? `${head.slice(0, 22).trim()}...` : head;
    return `L${idx}: ${compact}`;
  }
  return raw;
}

export const DrexTab: React.FC<DrexTabProps> = ({ manifest, body, decision }) => {
  const [lightbox, setLightbox] = useState<{ url: string; title: string } | null>(null);

  useEffect(() => {
    if (!lightbox) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setLightbox(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [lightbox]);

  if (!manifest || !decision) {
    return (
      <div className="empty-state" style={{ padding: '16px' }}>
        Select a part on the left to inspect its manufacturing decision, drawings, flags, and AI confidence.
      </div>
    );
  }

  const drex = decision.drex_decision;
  const isCots = isCotsDecision(decision);
  const { multiviewUrl, drawingUrl } = findPreviewImagesForBody(manifest, body, decision);
  const matchedPage = decision.matched_drawing_page ?? drex?.matched_drawing_page ?? null;
  const redesignRecs = decision.redesign_recommendations || [];
  const totalUnitSavings = redesignRecs.reduce(
    (acc, r) => acc + Math.max(0, r.estimated_savings_usd_per_unit || 0),
    0
  );

  const distributions = [
    {
      key: 'process',
      title: 'Manufacturing process',
      chosen: isCots
        ? formatCotsCategory(decision.part_category || drex?.part_category).replace(/^COTS[:\s]+/i, '')
        : formatChoiceLabel(decision.process || drex?.recommended_process || ''),
      entries: sortProbMap(drex?.process_probabilities),
    },
    {
      key: 'material',
      title: 'Material',
      chosen: decision.material_name || decision.material_id || drex?.inferred_material,
      entries: sortProbMap(drex?.material_probabilities),
    },
    {
      key: 'finish',
      title: 'Surface finish',
      chosen: formatChoiceLabel(decision.finish || drex?.inferred_finish || ''),
      entries: sortProbMap(drex?.finish_probabilities),
    },
    {
      key: 'tolerance',
      title: 'Tolerance grade',
      chosen:
        decision.tightest_tolerance_mm !== undefined && decision.tightest_tolerance_mm !== null
          ? `±${decision.tightest_tolerance_mm} mm`
          : undefined,
      entries: sortProbMap(drex?.tolerance_probabilities),
    },
    {
      key: 'risk',
      title: 'Machinability risk',
      chosen:
        drex?.dfm_risk_probability !== undefined
          ? `${(drex.dfm_risk_probability * 100).toFixed(1)}% risk`
          : undefined,
      entries: sortProbMap(drex?.risk_probabilities),
    },
  ];

  const noulItems: Array<{ label: string; score: number; confidence?: number | null }> = [];
  if (drex?.questions && drex.questions.length > 0) {
    for (const q of drex.questions.slice(0, 6)) {
      const val = q.probability ?? q.confidence;
      if (typeof val === 'number') {
        noulItems.push({
          label: q.question_id || q.criterion || 'Criterion',
          score: val,
          confidence: q.confidence,
        });
      }
    }
  } else {
    for (const dist of distributions) {
      if (dist.entries.length > 0) {
        noulItems.push({
          label: dist.title,
          score: dist.entries[0].probability,
        });
      }
    }
  }

  const qTelemetry = drex?.questions?.find((q) => q.telemetry)?.telemetry;
  const totalTokens = drex?.total_tokens ?? qTelemetry?.total_tokens;
  const latencyMs = drex?.total_latency_ms ?? qTelemetry?.latency_ms;
  const costUsd = drex?.total_cost_usd ?? qTelemetry?.estimated_cost_usd ?? qTelemetry?.cost_usd;
  const modelName =
    drex?.drex_model_used || manifest.drex_model_used || qTelemetry?.model || 'drex-max';

  const [escalations, ambiguities] = dedupeFlagGroups([
    [
      ...(decision.escalations || []),
      ...(decision.dfm_reasons || []),
      ...(drex?.dfm_flags || []),
    ],
    [...(drex?.ambiguities || [])],
  ]);
  const [callouts] = dedupeFlagGroups([
    [
      ...(decision.drawing_callouts_injected || []),
      ...(drex?.drawing_callouts || []),
      ...(decision.thread_callouts || []),
    ],
  ]);

  const hasDrawingSpecs =
    decision.tight_tolerance_active ||
    decision.thread_tap_active ||
    decision.surface_roughness_active;

  return (
    <div data-testid="drex-tab">
      {/* Purchased Hardware Banner */}
      {isCots && (
        <div className="inspector-section" data-testid="drex-cots-card">
          <div className="section-title-row">
            <span className="section-title">Purchased hardware</span>
            <span className="status-pill is-cots">Buy COTS</span>
          </div>
          <div className="kv-grid">
            <div className="kv-item">
              <span className="kv-label">Category</span>
              <span className="kv-value">
                {formatCotsCategory(decision.part_category || drex?.part_category).replace(/^COTS[:\s]+/i, '')}
              </span>
            </div>
            <div className="kv-item">
              <span className="kv-label">Catalog unit estimate</span>
              <span className="kv-value" style={{ color: 'var(--cots)' }}>
                {decision.cots_unit_cost_usd
                  ? fmtCurrency(decision.cots_unit_cost_usd, 2)
                  : 'Standard BOM'}
              </span>
            </div>
          </div>
          {drex?.cots_probability !== undefined && drex.cots_probability > 0 && (
            <div style={{ marginTop: 8, fontSize: 'var(--fs-13)', color: 'var(--ink-2)' }}>
              Classification confidence:{' '}
              <strong style={{ color: 'var(--cots)' }}>
                {(drex.cots_probability * 100).toFixed(1)}%
              </strong>
            </div>
          )}
        </div>
      )}

      {/* Redesign Savings Callout */}
      {redesignRecs.length > 0 && (
        <div className="inspector-section" data-testid="dfm-redesign-savings">
          <div className="section-title-row">
            <span className="section-title">Redesign savings</span>
            {totalUnitSavings > 0 && (
              <span className="savings-pill">-{fmtCurrency(totalUnitSavings, 2)}/unit</span>
            )}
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
                <div style={{ fontSize: 'var(--fs-13)', color: 'var(--ink-2)', lineHeight: 1.45 }}>
                  {rec.recommended_change}
                </div>
                <div className="dfm-savings-meta">
                  <span>
                    {(rec.current_process || '5_axis_or_edm').replace(/_/g, ' ')} →{' '}
                    {(rec.target_process || 'cnc_3axis_mill').replace(/_/g, ' ')}
                  </span>
                  {rec.current_unit_cost_usd !== undefined &&
                    rec.redesigned_unit_cost_usd !== undefined &&
                    rec.current_unit_cost_usd > 0 && (
                      <span>
                        {fmtCurrency(rec.current_unit_cost_usd, 0)} →{' '}
                        {fmtCurrency(rec.redesigned_unit_cost_usd, 0)}
                      </span>
                    )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Drawings and 3D Renders */}
      <div className="inspector-section">
        <div className="section-title-row">
          <span className="section-title">Drawings and renders</span>
          <span className="section-meta">
            {matchedPage ? `Page ${matchedPage}, ` : ''}Select an image to enlarge
          </span>
        </div>
        {multiviewUrl || drawingUrl ? (
          <div className="image-preview-grid">
            <div
              className="image-preview-box"
              onClick={() =>
                multiviewUrl && setLightbox({ url: multiviewUrl, title: 'CAD multiview render' })
              }
            >
              {multiviewUrl ? (
                <img src={multiviewUrl} alt="CAD Multiview Render" />
              ) : (
                <div className="empty-state" style={{ padding: '44px 12px', textAlign: 'center' }}>
                  No CAD render
                </div>
              )}
              <div className="image-preview-caption">CAD multiview</div>
            </div>

            <div
              className="image-preview-box"
              onClick={() =>
                drawingUrl &&
                setLightbox({
                  url: drawingUrl,
                  title: matchedPage
                    ? `2D engineering drawing (Page ${matchedPage})`
                    : '2D engineering drawing',
                })
              }
            >
              {drawingUrl ? (
                <img src={drawingUrl} alt="2D Engineering Drawing" />
              ) : (
                <div className="empty-state" style={{ padding: '44px 12px', textAlign: 'center' }}>
                  No 2D drawing attached
                </div>
              )}
              <div className="image-preview-caption">
                2D drawing{matchedPage ? ` (Page ${matchedPage})` : ''}
              </div>
            </div>
          </div>
        ) : (
          <div className="empty-state">
            No CAD render or 2D drawing images were attached to this job.
          </div>
        )}
      </div>

      {/* Flags and Drawing Callouts */}
      {(escalations.length > 0 || callouts.length > 0 || ambiguities.length > 0 || hasDrawingSpecs) && (
        <div className="inspector-section">
          <div className="section-title-row">
            <span className="section-title">Flags and drawing callouts</span>
            {escalations.length > 0 && (
              <span className="status-pill is-warn">
                {escalations.length} flag{escalations.length === 1 ? '' : 's'}
              </span>
            )}
          </div>

          {hasDrawingSpecs && (
            <div className="kv-grid kv-grid-3" style={{ marginBottom: 10 }}>
              {decision.tight_tolerance_active && (
                <div className="kv-item">
                  <span className="kv-label">Tight tolerance</span>
                  <span className="kv-value" style={{ color: 'var(--brand)' }}>
                    ±{decision.tightest_tolerance_mm ?? 0.015} mm
                  </span>
                </div>
              )}
              {decision.thread_tap_active && (
                <div className="kv-item">
                  <span className="kv-label">Thread / tap</span>
                  <span className="kv-value" style={{ color: 'var(--brand)' }}>
                    Active
                  </span>
                </div>
              )}
              {decision.surface_roughness_active && (
                <div className="kv-item">
                  <span className="kv-label">Surface Ra</span>
                  <span className="kv-value" style={{ color: 'var(--brand)' }}>
                    {decision.surface_finish_ra_um ?? '0.8'} µm
                  </span>
                </div>
              )}
            </div>
          )}

          <div className="callout-list">
            {escalations.map((reason, idx) => (
              <div key={`esc-${idx}`} className="callout-row is-warning">
                {reason.replace(/\s*>=\s*/g, ' ≥ ')}
              </div>
            ))}
            {ambiguities.map((amb, idx) => (
              <div key={`amb-${idx}`} className="callout-row is-error">
                {amb.replace(/\s*>=\s*/g, ' ≥ ')}
              </div>
            ))}
            {callouts.map((note, idx) => (
              <div key={`note-${idx}`} className="callout-row">
                {note.replace(/\s*>=\s*/g, ' ≥ ')}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Model Confidence */}
      <div className="inspector-section">
        <div className="section-title-row">
          <span className="section-title">How Zero-CAM chose this route</span>
          <span className="section-meta">Model confidence</span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 13 }}>
          {distributions.map((sec) => (
            <div key={sec.key}>
              <div className="row-between" style={{ marginBottom: 5 }}>
                <span className="kv-label">{sec.title}</span>
                <span style={{ fontSize: 'var(--fs-13)', color: 'var(--brand)', fontWeight: 600 }}>
                  {sec.chosen || '—'}
                </span>
              </div>
              {sec.entries.length > 0 ? (
                <div className="prob-list">
                  {sec.entries.slice(0, 4).map((item, idx) => {
                    const pct = Math.max(0, Math.min(100, item.probability * 100));
                    const barClass =
                      sec.key === 'risk'
                        ? item.label.toLowerCase().includes('high') || pct > 40
                          ? 'is-crimson'
                          : 'is-amber'
                        : idx === 0
                          ? item.label.toLowerCase().includes('unmachin')
                            ? 'is-crimson'
                            : 'is-emerald'
                          : pct > 25
                            ? 'is-amber'
                            : '';
                    return (
                      <div key={item.label} className="prob-row">
                        <span className="prob-label" title={item.label}>
                          {formatChoiceLabel(item.label)}
                        </span>
                        <div className="prob-track">
                          <div className={`prob-fill ${barClass}`} style={{ width: `${pct}%` }} />
                        </div>
                        <span className="prob-pct">{pct.toFixed(1)}%</span>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div style={{ fontSize: 'var(--fs-12)', color: 'var(--ink-3)' }}>
                  Resolved from rules: {sec.chosen || 'N/A'}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Collapsible Technical AI Run & Criteria */}
      <div className="inspector-section">
        <details className="trace-details">
          <summary>
            <span>
              Technical AI details{drex?.questions?.length ? ` (${drex.questions.length} criteria)` : ''}
            </span>
            <span className="section-meta" data-testid="drex-model-used">
              {modelName}
            </span>
          </summary>

          <div style={{ marginTop: 12, display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="kv-grid kv-grid-3">
              <div className="kv-item">
                <span className="kv-label">Tokens</span>
                <span className="kv-value">
                  {totalTokens !== undefined ? totalTokens.toLocaleString() : '—'}
                </span>
              </div>
              <div className="kv-item">
                <span className="kv-label">Latency</span>
                <span className="kv-value">
                  {latencyMs !== undefined ? `${Math.round(latencyMs)} ms` : '—'}
                </span>
              </div>
              <div className="kv-item">
                <span className="kv-label">API cost</span>
                <span className="kv-value">{fmtCurrency(costUsd, 5)}</span>
              </div>
            </div>

            {noulItems.length > 0 && (
              <div className="criterion-grid">
                {noulItems.map((item, idx) => {
                  const clamped = Math.max(0, Math.min(1, item.score));
                  const pct = clamped * 100;
                  const barColor =
                    clamped >= 0.8
                      ? 'var(--ok)'
                      : clamped >= 0.55
                        ? 'var(--brand)'
                        : 'var(--warn)';
                  return (
                    <div key={`${item.label}-${idx}`} className="criterion-cell" title={item.label}>
                      <div className="criterion-head">
                        <span className="criterion-name">{formatNoulLabel(item.label)}</span>
                        <span className="criterion-score" style={{ color: barColor }}>
                          {pct.toFixed(0)}%
                        </span>
                      </div>
                      <div className="criterion-bar">
                        <div
                          className="criterion-bar-fill"
                          style={{ width: `${pct}%`, background: barColor }}
                        />
                      </div>
                      {item.confidence !== undefined && item.confidence !== null && (
                        <span className="criterion-conf">Conf {fmtNum(item.confidence * 100, 1)}%</span>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {drex?.questions && drex.questions.length > 0 && (
              <div className="table-scroll">
                <table className="cad-table">
                  <thead>
                    <tr>
                      <th>Criterion</th>
                      <th>Verdict</th>
                      <th className="num">Prob</th>
                    </tr>
                  </thead>
                  <tbody>
                    {drex.questions.map((q, idx) => (
                      <tr key={`${q.question_id || idx}`} title={q.rationale || q.question}>
                        <td style={{ whiteSpace: 'normal', fontSize: 'var(--fs-12)' }}>
                          {q.question_id || q.criterion || q.question}
                        </td>
                        <td style={{ color: 'var(--brand)', fontWeight: 600 }}>
                          {q.verdict || q.answer || '—'}
                        </td>
                        <td className="num">
                          {q.probability !== undefined && q.probability !== null
                            ? `${(q.probability * 100).toFixed(1)}%`
                            : q.confidence !== undefined && q.confidence !== null
                              ? `${(q.confidence * 100).toFixed(1)}%`
                              : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </details>
      </div>

      {lightbox && (
        <div className="lightbox-backdrop" onClick={() => setLightbox(null)}>
          <div className="lightbox-frame" onClick={(e) => e.stopPropagation()}>
            <div className="panel-header">
              <span>{lightbox.title}</span>
              <button
                type="button"
                className="cad-btn cad-btn-sm"
                onClick={() => setLightbox(null)}
              >
                Close
              </button>
            </div>
            <img src={lightbox.url} alt={lightbox.title} />
          </div>
        </div>
      )}
    </div>
  );
};
