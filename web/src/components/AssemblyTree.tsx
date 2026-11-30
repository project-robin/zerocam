import React from 'react';
import type { CompileManifest } from '../types/manifest';
import {
  aggregateBodyVerifyStatus,
  findCamForBody,
  findDecisionForBody,
  findPartQuoteForBody,
  findVerificationsForBody,
  fmtCycle,
  fmtCycleTitle,
  fmtNum,
  formatCotsCategory,
  getBodyBBox,
  isCotsDecision,
  resolveCycleTimeSec,
} from '../utils/manifestHelpers';

interface AssemblyTreeProps {
  manifest: CompileManifest | null;
  selectedBodyIndex: number;
  onSelectBody: (index: number) => void;
}

export function formatProcessDisplay(process: string | undefined, partCategory?: string): string {
  const cat = (partCategory || '').toLowerCase();
  const raw = (process || 'UNKNOWN').toLowerCase();
  if (cat.startsWith('cots_') || cat === 'cots' || raw.includes('cots')) {
    return formatCotsCategory(partCategory).replace(/^COTS[:\s]+/i, 'Off-the-shelf: ');
  }
  if (raw.includes('3plus2') || raw.includes('indexed_5axis')) return '3+2 Indexed 5-Axis';
  if (raw.includes('unmachin')) return 'Needs 5-Axis or EDM';
  if (raw.includes('mill_turn')) return 'CNC Mill-Turn';
  if (raw.includes('lathe') || raw.includes('turn')) return '2-Axis CNC Lathe';
  if (raw.includes('sheet') || raw.includes('laser')) return 'Laser Sheet Metal';
  if (raw.includes('mill')) return '3-Axis CNC Mill';
  return process || 'Unknown';
}

export const AssemblyTree: React.FC<AssemblyTreeProps> = ({
  manifest,
  selectedBodyIndex,
  onSelectBody,
}) => {
  const bodies = manifest?.assembly?.bodies || [];

  let readyCount = 0;
  let cotsCount = 0;
  let rejectedCount = 0;
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i];
    const d = findDecisionForBody(manifest, b.name, b.body_id, i);
    const c = findCamForBody(manifest, b.name, b.body_id, i);
    if (isCotsDecision(d)) {
      cotsCount++;
      continue;
    }
    const rej =
      Boolean(c?.dfm_rejection?.rejected) || d?.is_machinable === false || c?.status === 'rejected';
    if (rej) rejectedCount++;
    else readyCount++;
  }

  const total = Math.max(1, bodies.length);

  return (
    <aside className="panel panel-left" data-testid="assembly-tree">
      <div className="panel-header">
        <span>Parts</span>
        <span className="panel-header-meta">
          {bodies.length} {bodies.length === 1 ? 'part' : 'parts'}
        </span>
      </div>

      {bodies.length > 0 && (
        <div className="health-bar-track" aria-label="Assembly status summary">
          {readyCount > 0 && (
            <div
              className="health-bar-seg is-ok"
              style={{ width: `${(readyCount / total) * 100}%` }}
              title={`${readyCount} ready to machine`}
            />
          )}
          {cotsCount > 0 && (
            <div
              className="health-bar-seg is-cots"
              style={{ width: `${(cotsCount / total) * 100}%` }}
              title={`${cotsCount} off-the-shelf`}
            />
          )}
          {rejectedCount > 0 && (
            <div
              className="health-bar-seg is-bad"
              style={{ width: `${(rejectedCount / total) * 100}%` }}
              title={`${rejectedCount} redesign needed`}
            />
          )}
        </div>
      )}

      <div className="panel-scroll body-list">
        {manifest && bodies.length === 0 && (
          <div className="empty-state" style={{ padding: '16px 14px' }}>
            No solid parts were found in this CAD assembly. Upload a STEP file containing 3D solid bodies.
          </div>
        )}

        {bodies.map((body, idx) => {
          const decision = findDecisionForBody(manifest, body.name, body.body_id, idx);
          const cam = findCamForBody(manifest, body.name, body.body_id, idx);
          const partQuote = findPartQuoteForBody(manifest, body.name, body.body_id, idx);
          const verReports = findVerificationsForBody(manifest, body.name, body.body_id, idx);
          const bbox = getBodyBBox(body);

          const isSelected = idx === selectedBodyIndex;
          const isCots = isCotsDecision(decision);
          const rawProcess = decision?.process || cam?.process || 'unknown';
          const partCat = decision?.part_category || decision?.drex_decision?.part_category;
          const processLabel = formatProcessDisplay(rawProcess, partCat);

          const isDfmRejected =
            !isCots &&
            (Boolean(cam?.dfm_rejection?.rejected) ||
              decision?.is_machinable === false ||
              cam?.status === 'rejected');
          const verState = aggregateBodyVerifyStatus(verReports);
          const isEscalated =
            !isCots &&
            !isDfmRejected &&
            (Boolean(decision?.escalation_required) ||
              Boolean(decision?.requires_human_review) ||
              (decision?.escalations?.length ?? 0) > 0);

          const cycleSec = !isCots && !isDfmRejected ? resolveCycleTimeSec(partQuote, cam) : undefined;

          const holeCount = body.holes?.length ?? 0;
          const threadCount = body.threaded_holes?.length ?? 0;
          const pocketCount = body.pockets?.length ?? 0;
          const undercutCount = body.undercuts?.length ?? 0;
          const setupsCount = isCots
            ? 0
            : (decision?.setup_count ??
              cam?.setups?.length ??
              body.recommended_setup_orientations?.length ??
              body.accessible_setup_axes?.length ??
              (body.requires_multi_setup ? 2 : 1));

          const featureParts: string[] = [];
          if (!isCots && !isDfmRejected) {
            featureParts.push(`${setupsCount} setup${setupsCount === 1 ? '' : 's'}`);
          }
          if (holeCount > 0) featureParts.push(`${holeCount} hole${holeCount > 1 ? 's' : ''}`);
          if (threadCount > 0) featureParts.push(`${threadCount} thread${threadCount > 1 ? 's' : ''}`);
          if (pocketCount > 0) featureParts.push(`${pocketCount} pocket${pocketCount > 1 ? 's' : ''}`);
          if (undercutCount > 0 && !isCots) {
            featureParts.push(`${undercutCount} undercut`);
          }
          if (body.sheet_metal?.is_sheet_metal) {
            featureParts.push(`${fmtNum(body.sheet_metal.thickness_mm, 1)} mm sheet`);
          }

          return (
            <div
              key={`${body.body_id || body.name}-${idx}`}
              className={`body-row ${isSelected ? 'is-selected' : ''}`}
              onClick={() => onSelectBody(idx)}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectBody(idx);
                }
              }}
              data-testid={`body-item-${body.name}`}
            >
              <div className="body-row-top">
                {isCots ? (
                  <span
                    key={`${manifest?.job_id || 'job'}-pill-${idx}`}
                    className="status-pill is-cots pill-reveal"
                    style={{ animationDelay: `${idx * 45}ms` }}
                    data-testid={`cots-badge-${body.name}`}
                  >
                    Buy COTS
                  </span>
                ) : isDfmRejected ? (
                  <span
                    key={`${manifest?.job_id || 'job'}-pill-${idx}`}
                    className="status-pill is-bad pill-reveal"
                    style={{ animationDelay: `${idx * 45}ms` }}
                  >
                    Redesign needed
                  </span>
                ) : verState === 'pass' ? (
                  <span
                    key={`${manifest?.job_id || 'job'}-pill-${idx}`}
                    className="status-pill is-ok pill-reveal"
                    style={{ animationDelay: `${idx * 45}ms` }}
                  >
                    Ready
                  </span>
                ) : verState === 'fail' ? (
                  <span
                    key={`${manifest?.job_id || 'job'}-pill-${idx}`}
                    className="status-pill is-bad pill-reveal"
                    style={{ animationDelay: `${idx * 45}ms` }}
                  >
                    Check failed
                  </span>
                ) : (
                  <span
                    key={`${manifest?.job_id || 'job'}-pill-${idx}`}
                    className="status-pill is-muted pill-reveal"
                    style={{ animationDelay: `${idx * 45}ms` }}
                  >
                    Pending
                  </span>
                )}

                {cycleSec !== undefined && (
                  <span className="body-cycle-time" title={fmtCycleTitle(cycleSec)}>
                    {fmtCycle(cycleSec)}
                  </span>
                )}
              </div>

              <div className="body-name" title={body.name}>
                {body.name}
              </div>

              <div className="body-subtitle">
                <span title={rawProcess}>
                  {processLabel}
                  {!isCots && decision?.material_id ? `, ${decision.material_id}` : ''}
                </span>
                {isEscalated && (
                  <span
                    className="status-text status-text-sm status-amber"
                    title="Flagged for human engineering review"
                  >
                    Needs review
                  </span>
                )}
              </div>

              <div className="body-features-line">
                {fmtNum(bbox.dx, 0)} × {fmtNum(bbox.dy, 0)} × {fmtNum(bbox.dz, 0)} mm
                {featureParts.length > 0 ? `, ${featureParts.join(', ')}` : ''}
              </div>
            </div>
          );
        })}
      </div>
    </aside>
  );
};
