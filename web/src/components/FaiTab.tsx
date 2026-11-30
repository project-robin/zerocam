import React, { useEffect, useMemo, useState } from 'react';
import { fetchFaiPlan, resolveArtifactUrl } from '../api/client';
import type { BodyFeatures, CompileManifest, FaiPlan } from '../types/manifest';
import { findFaiPlanPath } from '../utils/manifestHelpers';

interface FaiTabProps {
  manifest: CompileManifest | null;
  selectedBody: BodyFeatures | null;
}

function formatProvenance(source?: string): { label: string; isDrawing: boolean } {
  const raw = (source || 'cad_brep').toLowerCase();
  const pageMatch = raw.match(/page[_\s-]?(\d+)/i);
  if (raw.includes('drex') || raw.includes('drawing')) {
    return {
      label: pageMatch ? `Drawing P${pageMatch[1]}` : '2D Drawing',
      isDrawing: true,
    };
  }
  if (raw.includes('email') || raw.includes('rfq')) {
    return { label: 'RFQ Email', isDrawing: true };
  }
  return { label: 'CAD Model', isDrawing: false };
}

export const FaiTab: React.FC<FaiTabProps> = ({ manifest, selectedBody }) => {
  const [faiPlan, setFaiPlan] = useState<FaiPlan | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scope, setScope] = useState<'body' | 'all'>('body');

  const files = manifest?.artifacts?.files || [];
  const faiPath = useMemo(() => findFaiPlanPath(manifest), [manifest]);

  useEffect(() => {
    setFaiPlan(null);
    setError(null);
    if (!manifest || !faiPath) return;

    const controller = new AbortController();
    setLoading(true);
    fetchFaiPlan(manifest.job_id, faiPath, files, controller.signal)
      .then((plan) => {
        if (!controller.signal.aborted) {
          setFaiPlan(plan);
        }
      })
      .catch((err: unknown) => {
        if (!controller.signal.aborted) {
          setError(err instanceof Error ? err.message : 'Failed to load fai_plan.json');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, [manifest?.job_id, faiPath]);

  const allChars = faiPlan?.characteristics || [];
  const bodyChars = useMemo(() => {
    if (!selectedBody) return allChars;
    return allChars.filter(
      (c) =>
        (selectedBody.body_id && c.body_id === selectedBody.body_id) ||
        c.body_name === selectedBody.name
    );
  }, [allChars, selectedBody]);

  const displayedChars = scope === 'body' && bodyChars.length > 0 ? bodyChars : allChars;
  const downloadHref =
    manifest && faiPath
      ? `${resolveArtifactUrl(manifest.job_id, faiPath, files)}?download=true`
      : null;

  if (!manifest) {
    return (
      <div className="empty-state" style={{ padding: '16px' }}>
        Compile an RFQ to view the AS9102 inspection checklist generated from CAD geometry and 2D drawing callouts.
      </div>
    );
  }

  return (
    <div data-testid="fai-tab">
      <div className="inspector-section">
        <div className="row-between" style={{ marginBottom: 10 }}>
          <div>
            <div className="section-title">
              Inspection plan ({faiPlan?.standard || 'AS9102'})
            </div>
            <div style={{ fontSize: 'var(--fs-12)', color: 'var(--ink-2)', marginTop: 2 }}>
              {loading
                ? 'Loading inspection plan...'
                : `${displayedChars.length} dimension${displayedChars.length === 1 ? '' : 's'} to inspect`}
            </div>
          </div>

          {downloadHref && (
            <a
              href={downloadHref}
              download="fai_plan.json"
              className="cad-btn cad-btn-sm"
              data-testid="download-fai-plan"
            >
              Download fai_plan.json
            </a>
          )}
        </div>

        {allChars.length > 0 && manifest.assembly.body_count > 1 && (
          <div className="segmented-group" role="group" aria-label="Inspection scope">
            <button
              type="button"
              className={`seg-btn ${scope === 'body' ? 'is-active' : ''}`}
              onClick={() => setScope('body')}
              disabled={bodyChars.length === 0}
            >
              Selected part ({bodyChars.length})
            </button>
            <button
              type="button"
              className={`seg-btn ${scope === 'all' || bodyChars.length === 0 ? 'is-active' : ''}`}
              onClick={() => setScope('all')}
            >
              Whole assembly ({allChars.length})
            </button>
          </div>
        )}
      </div>

      <div className="inspector-section">
        {error ? (
          <div className="callout-row is-error">{error}</div>
        ) : !faiPath ? (
          <div className="empty-state">
            No inspection plan file was generated for this compilation.
          </div>
        ) : loading ? (
          <div className="empty-state">Loading inspection characteristics...</div>
        ) : displayedChars.length === 0 ? (
          <div className="empty-state">
            No inspection dimensions recorded for this part. Switch to Whole assembly above to view all dimensions.
          </div>
        ) : (
          <div className="table-scroll">
            <table className="cad-table" data-testid="fai-table" style={{ fontSize: 'var(--fs-12)' }}>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Feature</th>
                  <th>Spec / Tol</th>
                  <th>Method</th>
                  <th>Source</th>
                </tr>
              </thead>
              <tbody>
                {displayedChars.map((ch, idx) => {
                  const prov = formatProvenance(ch.source_provenance);
                  const limits =
                    ch.lower_limit && ch.upper_limit
                      ? `${ch.lower_limit} – ${ch.upper_limit}`
                      : null;
                  return (
                    <tr key={`${ch.char_id}-${idx}`}>
                      <td style={{ color: 'var(--brand)', fontWeight: 700, whiteSpace: 'nowrap' }}>{ch.char_id}</td>
                      <td style={{ whiteSpace: 'normal' }}>
                        <div style={{ fontWeight: 600, color: 'var(--ink)' }}>
                          {ch.description || ch.feature_type}
                        </div>
                        <div style={{ fontSize: 'var(--fs-12)', color: 'var(--ink-3)' }}>
                          {ch.feature_type}
                          {scope === 'all' && ch.body_name ? `, ${ch.body_name}` : ''}
                        </div>
                      </td>
                      <td className="mono" title={limits || undefined} style={{ whiteSpace: 'normal' }}>
                        <div style={{ fontWeight: 600 }}>{ch.nominal}</div>
                        <div style={{ color: 'var(--ink-2)' }}>{ch.tolerance}</div>
                        {limits && (
                          <div style={{ fontSize: '0.6875rem', color: 'var(--ink-3)' }}>
                            {limits}
                          </div>
                        )}
                      </td>
                      <td style={{ whiteSpace: 'normal' }}>{ch.inspection_method}</td>
                      <td>
                        <span
                          className={`provenance-pill ${prov.isDrawing ? 'is-drawing' : ''}`}
                          title={ch.source_provenance || 'cad_brep'}
                        >
                          {prov.label}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
