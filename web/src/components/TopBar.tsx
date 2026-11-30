import React, { useRef } from 'react';
import type {
  CompileManifest,
  FixtureEntry,
  HealthResponse,
  PostProcessorId,
} from '../types/manifest';
import {
  aggregateBodyVerifyStatus,
  findCamForBody,
  findDecisionForBody,
  fmtCurrency,
  fmtNum,
  isCotsDecision,
} from '../utils/manifestHelpers';
import { sampleTitle } from '../utils/sampleJobs';
import { AiToggle } from './AiToggle';

interface TopBarProps {
  health: HealthResponse | null;
  healthError: string | null;
  fixtures: FixtureEntry[];
  selectedFixtureId: string;
  onSelectFixture: (id: string) => void;
  postProcessor: PostProcessorId;
  onSelectPostProcessor: (post: PostProcessorId) => void;
  uploadedFiles: File[];
  onFilesSelected: (files: File[]) => void;
  onClearUploads: () => void;
  onCompile: () => void;
  isCompiling: boolean;
  compileElapsedSec: number;
  compileError: string | null;
  onDismissError: () => void;
  manifest: CompileManifest | null;
  useDrex: boolean;
  drexAvailable: boolean;
  onToggleDrex: (next: boolean) => void;
  compileLabel: string;
}

const POST_OPTIONS: Array<{ id: PostProcessorId; label: string }> = [
  { id: 'fanuc', label: 'Fanuc' },
  { id: 'haas', label: 'Haas' },
  { id: 'grbl', label: 'GRBL' },
];

export const TopBar: React.FC<TopBarProps> = ({
  health,
  healthError,
  fixtures,
  selectedFixtureId,
  onSelectFixture,
  postProcessor,
  onSelectPostProcessor,
  uploadedFiles,
  onFilesSelected,
  onClearUploads,
  onCompile,
  isCompiling,
  compileElapsedSec,
  compileError,
  onDismissError,
  manifest,
  useDrex,
  drexAvailable,
  onToggleDrex,
  compileLabel,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const bodies = manifest?.assembly?.bodies || [];
  let passBodies = 0;
  let failBodies = 0;
  let cotsCount = 0;
  let dfmRejectedCount = 0;

  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i];
    const dec = findDecisionForBody(manifest, b.name, b.body_id, i);
    const cam = findCamForBody(manifest, b.name, b.body_id, i);
    if (isCotsDecision(dec)) {
      cotsCount++;
      continue;
    }
    const isRej =
      Boolean(cam?.dfm_rejection?.rejected) ||
      dec?.is_machinable === false ||
      cam?.status === 'rejected';
    if (isRej) {
      dfmRejectedCount++;
      continue;
    }
    const reps = (manifest?.verifications || []).filter(
      (v) => v.body_id === b.body_id || v.body_name === b.name
    );
    const st = aggregateBodyVerifyStatus(reps);
    if (st === 'pass') passBodies++;
    else if (st === 'fail') failBodies++;
  }

  const machinableTotal = Math.max(0, bodies.length - dfmRejectedCount - cotsCount);
  const activePostLabel = (manifest?.post_processor || postProcessor).toUpperCase();
  const activeDrexModel = manifest?.drex_model_used || 'Drex Max (auto-resolve)';
  const canCompile = !isCompiling && (uploadedFiles.length > 0 || Boolean(selectedFixtureId));

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    if (files.length > 0) {
      onFilesSelected(files);
    }
    e.target.value = '';
  };

  return (
    <>
      <header className="topbar" data-testid="topbar">
        <div className="topbar-left">
          <div className="brand-mark">
            <svg width="22" height="22" viewBox="0 0 22 22" fill="none" aria-hidden="true">
              <rect x="2" y="2" width="18" height="18" rx="4" stroke="var(--brand)" strokeWidth="1.8" />
              <circle cx="11" cy="11" r="3.5" stroke="var(--ink)" strokeWidth="1.6" />
              <path d="M11 3.5V6M11 16V18.5M3.5 11H6M16 11H18.5" stroke="var(--brand)" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
            <span className="brand-title">Zero-CAM</span>
          </div>

          {manifest && (
          <div className="topbar-controls">
            <label htmlFor="fixture-select" className="topbar-field-label">
              Job
            </label>
            <select
              id="fixture-select"
              data-testid="fixture-select"
              className="cad-select"
              value={uploadedFiles.length > 0 ? '__custom__' : selectedFixtureId}
              onChange={(e) => {
                if (e.target.value !== '__custom__') {
                  onClearUploads();
                  onSelectFixture(e.target.value);
                }
              }}
              disabled={isCompiling}
              style={{ minWidth: 184 }}
            >
              {fixtures.length === 0 && <option value="">No sample jobs loaded</option>}
              {fixtures.map((f) => (
                <option key={f.id} value={f.id}>
                  {sampleTitle(f.id, f.name)}
                </option>
              ))}
              {uploadedFiles.length > 0 && (
                <option value="__custom__">
                  Custom upload ({uploadedFiles.length} file{uploadedFiles.length > 1 ? 's' : ''})
                </option>
              )}
            </select>

            <div className="post-selector-wrap" role="group" aria-label="Machine controller">
              <span className="topbar-field-label">Controller</span>
              <div className="segmented-group" data-testid="post-processor-selector">
                {POST_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`seg-btn ${postProcessor === opt.id ? 'is-active' : ''}`}
                    onClick={() => onSelectPostProcessor(opt.id)}
                    disabled={isCompiling}
                    data-testid={`post-option-${opt.id}`}
                    title={`Generate G-code for ${opt.label} controller`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <AiToggle
              checked={useDrex}
              available={drexAvailable}
              disabled={isCompiling}
              onChange={onToggleDrex}
              tone="dark"
            />

            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".step,.stp,.txt,.md,.png,.jpg,.jpeg,.pdf"
              style={{ display: 'none' }}
              onChange={handleFileChange}
              data-testid="file-upload-input"
            />
            <button
              type="button"
              className="cad-btn"
              onClick={() => fileInputRef.current?.click()}
              disabled={isCompiling}
              title="Upload STEP assembly, RFQ email, or 2D drawings"
              data-testid="upload-btn"
            >
              Add files
            </button>

            {uploadedFiles.length > 0 && (
              <button
                type="button"
                className="cad-btn cad-btn-ghost cad-btn-sm"
                onClick={onClearUploads}
                disabled={isCompiling}
                title="Clear uploaded files"
              >
                Clear ({uploadedFiles.length})
              </button>
            )}

            <button
              type="button"
              className="cad-btn cad-btn-primary"
              onClick={onCompile}
              disabled={!canCompile}
              data-testid="compile-btn"
            >
              {isCompiling ? 'Compiling…' : 'Compile'}
            </button>
          </div>
          )}
        </div>

        <div className="topbar-right">
          {manifest && (
            <div className="topbar-telemetry">
              <span
                className={`status-pill ${
                  failBodies > 0
                    ? 'is-bad'
                    : dfmRejectedCount > 0
                      ? 'is-warn'
                      : passBodies > 0 || cotsCount > 0
                        ? 'is-ok'
                        : 'is-muted'
                }`}
                data-testid="verification-summary-badge"
                title={`Controller: ${activePostLabel}, AI model: ${activeDrexModel}`}
              >
                {passBodies} of {Math.max(1, machinableTotal)} verified
              </span>
              {cotsCount > 0 && (
                <span className="topbar-metric" style={{ color: 'var(--cots)', fontWeight: 600 }}>
                  {cotsCount} off-the-shelf
                </span>
              )}
              {dfmRejectedCount > 0 && (
                <span className="topbar-metric" style={{ color: 'var(--bad)', fontWeight: 600 }}>
                  {dfmRejectedCount} redesign needed
                </span>
              )}
              {manifest.quote?.total_price_usd !== undefined && (
                <span className="topbar-metric topbar-quote-total" title="Binding assembly quote total">
                  {fmtCurrency(manifest.quote.total_price_usd, 2)}
                </span>
              )}
              <span className="topbar-metric" title="Total compilation time">
                {fmtNum(manifest.total_duration_sec, 1)} s
              </span>
            </div>
          )}

          <span
            className="health-indicator"
            title={
              healthError
                ? 'Start the engine with zerocam serve, then reload.'
                : health
                  ? `API ${health.status}, AI model: ${activeDrexModel}`
                  : 'Checking engine connection...'
            }
            data-testid="api-health-badge"
          >
            <span
              className={`status-dot ${
                healthError ? 'dot-crimson' : health ? 'dot-emerald' : 'dot-amber'
              }`}
            />
            {healthError ? 'Engine offline' : health ? 'Engine ready' : 'Connecting'}
          </span>
        </div>
      </header>

      {manifest && isCompiling && (
        <div className="compile-progress-line" aria-hidden="true">
          <div className="compile-progress-bar" />
        </div>
      )}

      {manifest && (isCompiling || compileError) && (
        <div
          className={`compile-banner ${isCompiling ? 'is-running' : 'is-error'}`}
          data-testid="compile-banner"
        >
          <span>
            {isCompiling
              ? `Compiling ${compileLabel} for ${postProcessor.toUpperCase()}…`
              : `Compile failed: ${compileError}. Check the files and that the engine is running, then try again.`}
          </span>

          {isCompiling ? (
            <span style={{ fontWeight: 700 }}>{compileElapsedSec.toFixed(1)} s</span>
          ) : (
            <button
              type="button"
              className="cad-btn cad-btn-sm"
              onClick={onDismissError}
            >
              Dismiss
            </button>
          )}
        </div>
      )}
    </>
  );
};
