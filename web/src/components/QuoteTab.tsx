import React from 'react';
import type { BodyFeatures, CompileManifest, PartQuote } from '../types/manifest';
import { resolveArtifactUrl } from '../api/client';
import {
  collectBodyDownloads,
  findDecisionForBody,
  fmtCurrency,
  fmtCycle,
  fmtCycleTitle,
  fmtNum,
  isCotsDecision,
} from '../utils/manifestHelpers';

interface QuoteTabProps {
  manifest: CompileManifest | null;
  selectedBody: BodyFeatures | null;
  partQuote: PartQuote | null;
  onSelectBodyName: (bodyName: string) => void;
}

export const QuoteTab: React.FC<QuoteTabProps> = ({
  manifest,
  selectedBody,
  partQuote,
  onSelectBodyName,
}) => {
  if (!manifest || !manifest.quote) {
    return (
      <div className="empty-state" style={{ padding: '16px' }}>
        Compile an RFQ to view itemized part pricing, purchased hardware BOM, volume price breaks, and downloadable G-code files.
      </div>
    );
  }

  const quote = manifest.quote;
  const partList = quote.part_quotes || [];
  const cotsBom = quote.cots_bom || [];
  const nesting = partQuote?.nesting || partList.find((p) => p.nesting)?.nesting || null;
  const qtyBreaks =
    (partQuote?.quantity_breaks?.length ? partQuote.quantity_breaks : quote.quantity_breaks) || [];
  const downloads = collectBodyDownloads(manifest, selectedBody?.name || null);
  const files = manifest.artifacts?.files || [];

  const utilPct = nesting?.utilization_pct;
  const scrapPct =
    nesting?.scrap_pct ?? (utilPct !== undefined ? Math.max(0, 100 - utilPct) : undefined);

  const quoteMdFile = downloads.find((f) => f.name.toLowerCase() === 'quote.md');
  const quoteMdHref = quoteMdFile
    ? `${resolveArtifactUrl(manifest.job_id, quoteMdFile.url || quoteMdFile.name, files)}?download=true`
    : null;

  return (
    <div data-testid="quote-tab">
      {/* Executive Quote Summary */}
      <div className="inspector-section">
        <div className="row-between" style={{ marginBottom: 14 }}>
          <div>
            <div className="kv-label">Binding assembly total</div>
            <div
              style={{
                fontSize: 'var(--fs-32)',
                fontWeight: 700,
                color: 'var(--ink)',
                letterSpacing: '-0.02em',
                lineHeight: 1.15,
                marginTop: 2,
              }}
            >
              {fmtCurrency(quote.total_price_usd, 2)}
            </div>
          </div>
          {quoteMdHref && (
            <a href={quoteMdHref} download="quote.md" className="cad-btn cad-btn-primary">
              Download quote
            </a>
          )}
        </div>
        <div className="kv-grid kv-grid-3">
          <div className="kv-item">
            <span className="kv-label">Order quantity</span>
            <span className="kv-value">{quote.requested_quantity ?? 1} pcs</span>
          </div>
          <div className="kv-item">
            <span className="kv-label">Estimated lead time</span>
            <span className="kv-value">{quote.estimated_lead_time_days ?? 7} days</span>
          </div>
          <div className="kv-item">
            <span className="kv-label">Purchased hardware</span>
            <span
              className="kv-value"
              style={{ color: cotsBom.length > 0 ? 'var(--cots)' : undefined }}
            >
              {fmtCurrency(quote.cots_total_usd ?? 0, 2)}
            </span>
            <span className="kv-caption">
              {cotsBom.length === 0
                ? 'None in this job'
                : `${cotsBom.length} ${cotsBom.length === 1 ? 'item' : 'items'}`}
            </span>
          </div>
        </div>
      </div>

      {/* Itemized Part Cost Table */}
      <div className="inspector-section">
        <div className="section-title-row">
          <span className="section-title">Machined parts</span>
          <span className="section-meta">Select a row to inspect</span>
        </div>
        {partList.length > 0 ? (
          <div className="table-scroll">
            <table className="cad-table cad-table-clickable">
              <thead>
                <tr>
                  <th>Part</th>
                  <th className="num">Qty</th>
                  <th className="num">Cycle</th>
                  <th className="num">Unit</th>
                  <th className="num">Total</th>
                </tr>
              </thead>
              <tbody>
                {partList.map((pq, idx) => {
                  const isActive = pq.body_name === selectedBody?.name;
                  const dec = findDecisionForBody(manifest, pq.body_name, pq.body_id || null, idx);
                  const isCots = pq.status === 'cots' || isCotsDecision(dec);
                  const isRejected = !isCots && pq.status === 'dfm_rejected';
                  return (
                    <tr
                      key={`${pq.body_id || pq.body_name}-${idx}`}
                      onClick={() => onSelectBodyName(pq.body_name)}
                      className={isActive ? 'is-row-active' : undefined}
                    >
                      <td
                        style={{
                          color: isActive ? 'var(--brand)' : undefined,
                          fontWeight: isActive ? 700 : 600,
                        }}
                      >
                        <div>{pq.body_name}</div>
                        {isCots ? (
                          <span className="status-pill is-cots" style={{ marginTop: 3 }}>
                            Buy COTS
                          </span>
                        ) : isRejected ? (
                          <span
                            style={{
                              fontSize: 'var(--fs-12)',
                              color: 'var(--bad)',
                              fontWeight: 600,
                            }}
                          >
                            Redesign needed
                          </span>
                        ) : null}
                      </td>
                      <td className="num">{pq.requested_quantity ?? quote.requested_quantity ?? 1}</td>
                      <td className="num" title={fmtCycleTitle(pq.cycle_time_sec)}>
                        {fmtCycle(pq.cycle_time_sec)}
                      </td>
                      <td className="num">{fmtCurrency(pq.unit_price_usd, 2)}</td>
                      <td className="num" style={{ fontWeight: 700 }}>
                        {fmtCurrency(pq.total_price_usd, 2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-state">No itemized part rows available.</div>
        )}

        {partQuote?.cost_breakdown && (
          <div
            style={{
              marginTop: 14,
              paddingTop: 12,
              borderTop: '1px solid var(--border)',
            }}
          >
            <div className="kv-label" style={{ marginBottom: 8 }}>
              Cost breakdown for <strong>{partQuote.body_name}</strong>
            </div>
            <div className="kv-grid kv-grid-3">
              <div className="kv-item">
                <span className="kv-label">Material</span>
                <span className="kv-value">
                  {fmtCurrency(partQuote.cost_breakdown.material_cost_usd)}
                </span>
              </div>
              <div className="kv-item">
                <span className="kv-label">Machining</span>
                <span className="kv-value">
                  {fmtCurrency(partQuote.cost_breakdown.machining_cost_usd)}
                </span>
              </div>
              <div className="kv-item">
                <span className="kv-label">Setup</span>
                <span className="kv-value">
                  {fmtCurrency(partQuote.cost_breakdown.setup_cost_usd)}
                </span>
              </div>
              <div className="kv-item">
                <span className="kv-label">Finish</span>
                <span className="kv-value">
                  {fmtCurrency(partQuote.cost_breakdown.finish_cost_usd)}
                </span>
              </div>
              <div className="kv-item">
                <span className="kv-label">Inspection</span>
                <span className="kv-value">
                  {fmtCurrency(partQuote.cost_breakdown.inspection_cost_usd)}
                </span>
              </div>
              <div className="kv-item">
                <span className="kv-label">Tooling wear</span>
                <span className="kv-value">
                  {fmtCurrency(partQuote.cost_breakdown.tooling_wear_cost_usd)}
                </span>
              </div>
              <div className="kv-item">
                <span className="kv-label">Overhead</span>
                <span className="kv-value">
                  {fmtCurrency(partQuote.cost_breakdown.overhead_and_margin_usd)}
                </span>
              </div>
            </div>
            {partQuote.process_comparison && (
              <div
                data-testid="process-comparison-3plus2"
                style={{
                  marginTop: 12,
                  padding: '10px 12px',
                  borderRadius: 6,
                  background: 'rgba(14, 107, 168, 0.06)',
                  border: '1px solid rgba(14, 107, 168, 0.2)',
                  fontSize: 'var(--fs-12)',
                }}
              >
                <div style={{ fontWeight: 700, color: 'var(--brand)', marginBottom: 4 }}>
                  3+2 Single-Clamping vs. Multi-Setup 3-Axis
                </div>
                <div style={{ color: 'var(--ink-2)', lineHeight: 1.45 }}>
                  <strong>3+2 Indexed 5-Axis:</strong> 1 clamping ·{' '}
                  {partQuote.process_comparison.indexed_plane_count ?? 1} indexed planes ·{' '}
                  {fmtNum(partQuote.process_comparison.setup_time_3plus2_min ?? 30, 0)} min setup (
                  {fmtCurrency(partQuote.process_comparison.setup_cost_3plus2_usd ?? 0)}/pc) @{' '}
                  {fmtCurrency(partQuote.process_comparison.hourly_rate_3plus2_usd ?? 135, 0)}/hr
                </div>
                <div style={{ color: 'var(--ink-3)', lineHeight: 1.45, marginTop: 2 }}>
                  <strong>Multi-Setup 3-Axis:</strong>{' '}
                  {partQuote.process_comparison.equivalent_3axis_setups ?? 1} clampings ·{' '}
                  {fmtNum(partQuote.process_comparison.setup_time_3axis_min ?? 25, 0)} min setup (
                  {fmtCurrency(partQuote.process_comparison.setup_cost_3axis_usd ?? 0)}/pc) @{' '}
                  {fmtCurrency(partQuote.process_comparison.hourly_rate_3axis_usd ?? 85, 0)}/hr
                  {partQuote.process_comparison.three_axis_feasible === false
                    ? ' — not feasible on 3-axis (compound/angled faces)'
                    : ''}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Purchased COTS Hardware BOM */}
      {cotsBom.length > 0 && (
        <div className="inspector-section" data-testid="cots-bom-section">
          <div className="section-title-row">
            <span className="section-title">Purchased hardware (COTS)</span>
            <span className="status-pill is-cots">
              {cotsBom.length} {cotsBom.length === 1 ? 'item' : 'items'},{' '}
              {fmtCurrency(quote.cots_total_usd ?? 0, 2)}
            </span>
          </div>
          <div className="table-scroll">
            <table className="cad-table cad-table-clickable" data-testid="cots-bom-table">
              <thead>
                <tr>
                  <th>Hardware</th>
                  <th>Category / Vendor</th>
                  <th className="num">Qty</th>
                  <th className="num">Unit</th>
                  <th className="num">Total</th>
                </tr>
              </thead>
              <tbody>
                {cotsBom.map((item, idx) => {
                  const isActive = item.body_name === selectedBody?.name;
                  return (
                    <tr
                      key={`${item.body_id || item.body_name}-${idx}`}
                      onClick={() => onSelectBodyName(item.body_name)}
                      className={isActive ? 'is-row-active' : undefined}
                    >
                      <td style={{ fontWeight: 600 }}>
                        <div>{item.body_name}</div>
                        {item.description && (
                          <div style={{ fontSize: 'var(--fs-12)', color: 'var(--ink-3)', fontWeight: 400 }}>
                            {item.description}
                          </div>
                        )}
                      </td>
                      <td style={{ whiteSpace: 'normal' }}>
                        <div style={{ color: 'var(--cots)', fontWeight: 600 }}>
                          {item.category.replace(/_/g, ' ')}
                        </div>
                        <div style={{ fontSize: 'var(--fs-12)', color: 'var(--ink-3)' }}>
                          {item.vendor_hint || 'McMaster-Carr'}
                        </div>
                      </td>
                      <td className="num">{item.quantity}</td>
                      <td className="num">{fmtCurrency(item.unit_cost_usd, 2)}</td>
                      <td className="num" style={{ fontWeight: 700 }}>
                        {fmtCurrency(item.total_cost_usd, 2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Raw-Bar Nesting */}
      <div className="inspector-section">
        <div className="section-title-row">
          <span className="section-title">Bar stock utilization</span>
          {utilPct !== undefined && (
            <span className={`status-pill ${utilPct >= 65 ? 'is-ok' : 'is-warn'}`}>
              {fmtNum(utilPct, 1)}% utilized
            </span>
          )}
        </div>
        {nesting ? (
          <>
            <div className="kv-grid" style={{ marginBottom: 10 }}>
              <div className="kv-item">
                <span className="kv-label">Stock spec</span>
                <span className="kv-value">
                  {nesting.stock_spec_label || nesting.material_id || '—'}
                </span>
              </div>
              <div className="kv-item">
                <span className="kv-label">Bars / parts per bar</span>
                <span className="kv-value">
                  {nesting.bars_required ?? '—'} bars, {nesting.parts_per_bar ?? '—'} pcs/bar
                </span>
              </div>
              <div className="kv-item">
                <span className="kv-label">Utilization</span>
                <span className="kv-value" style={{ color: 'var(--ok)' }}>
                  {fmtNum(utilPct, 1)}%
                </span>
              </div>
              <div className="kv-item">
                <span className="kv-label">Scrap / kerf loss</span>
                <span className="kv-value" style={{ color: 'var(--warn)' }}>
                  {fmtNum(scrapPct, 1)}%
                </span>
              </div>
            </div>

            {utilPct !== undefined && (
              <div
                style={{
                  display: 'flex',
                  height: 7,
                  width: '100%',
                  background: 'var(--surface-subtle)',
                  borderRadius: 999,
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    width: `${Math.min(100, Math.max(0, utilPct))}%`,
                    background: 'var(--ok)',
                  }}
                  title={`Utilized: ${fmtNum(utilPct, 1)}%`}
                />
                <div
                  style={{
                    flex: 1,
                    background: 'var(--warn-border)',
                  }}
                  title={`Scrap: ${fmtNum(scrapPct, 1)}%`}
                />
              </div>
            )}
          </>
        ) : (
          <div className="empty-state">No bar stock nesting summary for this part.</div>
        )}
      </div>

      {/* Quantity Price Breaks */}
      <div className="inspector-section">
        <div className="section-title-row">
          <span className="section-title">Volume price breaks</span>
          <span className="section-meta">1, 10, 50, 100 pcs</span>
        </div>
        {qtyBreaks.length > 0 ? (
          <div className="table-scroll">
            <table className="cad-table">
              <thead>
                <tr>
                  <th>Qty</th>
                  <th className="num">Unit price</th>
                  <th className="num">Total</th>
                  <th className="num">Lead time</th>
                </tr>
              </thead>
              <tbody>
                {qtyBreaks.map((qb, idx) => {
                  const isRequested =
                    qb.quantity === (partQuote?.requested_quantity ?? quote.requested_quantity);
                  return (
                    <tr
                      key={`${qb.quantity}-${idx}`}
                      className={isRequested ? 'is-row-active' : undefined}
                    >
                      <td
                        style={{
                          color: isRequested ? 'var(--brand)' : undefined,
                          fontWeight: isRequested ? 700 : 500,
                        }}
                      >
                        {qb.quantity} pcs
                      </td>
                      <td className="num">{fmtCurrency(qb.unit_price_usd, 2)}</td>
                      <td className="num">{fmtCurrency(qb.total_price_usd, 2)}</td>
                      <td className="num">
                        {qb.lead_time_days !== undefined ? `${qb.lead_time_days} d` : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-state">No volume price breaks generated.</div>
        )}
      </div>

      {/* Exports & Downloads */}
      <div className="inspector-section">
        <div className="section-title-row">
          <span className="section-title">Downloads &amp; G-code files</span>
          <span className="section-meta">{downloads.length} files</span>
        </div>
        {downloads.length > 0 ? (
          <div className="export-list">
            {downloads.map((file) => {
              const baseHref = resolveArtifactUrl(manifest.job_id, file.url || file.name, files);
              const href = baseHref.includes('?') ? `${baseHref}&download=true` : `${baseHref}?download=true`;
              const ext = file.name.split('.').pop()?.toUpperCase() || 'FILE';
              return (
                <a
                  key={file.name}
                  href={href}
                  download={file.name}
                  className="export-row"
                  data-testid={`download-${file.name}`}
                >
                  <span
                    className="mono"
                    style={{
                      fontSize: 'var(--fs-12)',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {file.name}
                  </span>
                  <span
                    style={{
                      fontSize: 'var(--fs-12)',
                      fontWeight: 600,
                      color: 'var(--brand)',
                      flexShrink: 0,
                    }}
                  >
                    Download {ext}
                  </span>
                </a>
              );
            })}
          </div>
        ) : (
          <div className="empty-state">
            No downloadable .nc, .dxf, or quote files available for this part.
          </div>
        )}
      </div>
    </div>
  );
};
