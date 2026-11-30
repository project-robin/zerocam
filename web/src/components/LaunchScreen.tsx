import React, { useRef, useState } from 'react';
import type { FixtureEntry, PostProcessorId } from '../types/manifest';
import { SAMPLE_JOBS, SAMPLE_ORDER } from '../utils/sampleJobs';
import { AiToggle } from './AiToggle';

interface LaunchScreenProps {
  fixtures: FixtureEntry[];
  engineOnline: boolean;
  engineError: string | null;
  postProcessor: PostProcessorId;
  onSelectPostProcessor: (post: PostProcessorId) => void;
  useDrex: boolean;
  drexAvailable: boolean;
  onToggleDrex: (next: boolean) => void;
  isCompiling: boolean;
  compileElapsedSec: number;
  compileLabel: string;
  compileError: string | null;
  onDismissError: () => void;
  onCompileSample: (fixtureId: string) => void;
  onCompileFiles: (files: File[]) => void;
}

const POST_OPTIONS: Array<{ id: PostProcessorId; label: string }> = [
  { id: 'fanuc', label: 'Fanuc' },
  { id: 'haas', label: 'Haas' },
  { id: 'grbl', label: 'GRBL' },
];

const ROUTE_STEPS: Array<{ title: string; detail: string }> = [
  {
    title: 'Read the files',
    detail: 'STEP model, drawings and RFQ email. Tolerances, threads and finishes come from the drawing.',
  },
  {
    title: 'Route each part',
    detail: 'Mill, lathe, laser or buy off the shelf. Parts that cannot be made are rejected with a reason.',
  },
  {
    title: 'Write the program',
    detail: 'Toolpaths and G-code for the controller you pick, one program per setup.',
  },
  {
    title: 'Simulate every cut',
    detail: 'A separate checker replays the G-code for gouges, collisions and tool reach.',
  },
  {
    title: 'Price the job',
    detail: 'Stock, machine time, setups and quantity breaks, part by part.',
  },
];

export const LaunchScreen: React.FC<LaunchScreenProps> = ({
  fixtures,
  engineOnline,
  engineError,
  postProcessor,
  onSelectPostProcessor,
  useDrex,
  drexAvailable,
  onToggleDrex,
  isCompiling,
  compileElapsedSec,
  compileLabel,
  compileError,
  onDismissError,
  onCompileSample,
  onCompileFiles,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);

  const available = new Set(fixtures.map((f) => f.id));
  const samples = SAMPLE_ORDER.filter((id) => available.has(id));
  const locked = isCompiling || !engineOnline;

  return (
    <div
      className={`launch ${isDragOver ? 'is-drag-over' : ''}`}
      data-testid="launch-screen"
      onDragOver={(e) => {
        e.preventDefault();
        if (!locked && !isDragOver) setIsDragOver(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setIsDragOver(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragOver(false);
        if (locked) return;
        const files = Array.from(e.dataTransfer.files || []);
        if (files.length > 0) onCompileFiles(files);
      }}
    >
      <div className="launch-inner">
        <section className="launch-main" aria-labelledby="launch-heading">
          {isCompiling ? (
            <div className="launch-running" aria-live="polite">
              <h1 id="launch-heading" className="launch-headline is-running">
                Compiling {compileLabel}
              </h1>
              <p className="launch-lede">
                Program for {postProcessor.toUpperCase()},{' '}
                {useDrex && drexAvailable ? 'drawings read with AI' : 'geometry rules only'}. The
                one-part sample takes about 15 seconds; packs with several parts can take a few
                minutes.
              </p>
              <div className="launch-clock" data-testid="compile-clock">
                {compileElapsedSec.toFixed(1)}
                <span>s</span>
              </div>
              <div className="compile-progress-line">
                <div className="compile-progress-bar" />
              </div>
            </div>
          ) : (
            <>
              <h1 id="launch-heading" className="launch-headline">
                Drop an RFQ. Get G-code you can check.
              </h1>
              <p className="launch-lede">
                Zero-CAM reads the CAD model, drawings and email, decides how each part gets made,
                writes the CNC program, simulates every cut and prices the job.
              </p>

              {(compileError || engineError) && (
                <div className="launch-alert" role="alert">
                  {compileError ? (
                    <>
                      <span>
                        Compile failed: {compileError}. Check the files and try again.
                      </span>
                      <button type="button" className="cad-btn cad-btn-sm" onClick={onDismissError}>
                        Dismiss
                      </button>
                    </>
                  ) : (
                    <span>
                      The engine is not running. Start it with <code>zerocam serve</code>, then
                      reload this page.
                    </span>
                  )}
                </div>
              )}

              <div className="launch-drop">
                <div className="launch-drop-text">
                  <strong>Drop your RFQ files here</strong>
                  <span>STEP or STP models, PNG or PDF drawings, and the email as TXT.</span>
                </div>
                <input
                  ref={inputRef}
                  type="file"
                  multiple
                  accept=".step,.stp,.txt,.md,.png,.jpg,.jpeg,.pdf"
                  hidden
                  onChange={(e) => {
                    const files = Array.from(e.target.files || []);
                    if (files.length > 0) onCompileFiles(files);
                    e.target.value = '';
                  }}
                  data-testid="launch-file-input"
                />
                <button
                  type="button"
                  className="cad-btn cad-btn-primary cad-btn-lg"
                  onClick={() => inputRef.current?.click()}
                  disabled={locked}
                >
                  Choose files
                </button>
              </div>

              <div className="launch-options">
                <div className="launch-option" role="group" aria-label="Machine controller">
                  <span className="launch-option-label">Controller</span>
                  <div className="segmented-group">
                    {POST_OPTIONS.map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        className={`seg-btn ${postProcessor === opt.id ? 'is-active' : ''}`}
                        aria-pressed={postProcessor === opt.id}
                        onClick={() => onSelectPostProcessor(opt.id)}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
                <AiToggle
                  checked={useDrex}
                  available={drexAvailable}
                  onChange={onToggleDrex}
                />
              </div>

              <h2 className="launch-subhead">Or open a sample job</h2>
              {samples.length > 0 ? (
                <ul className="sample-list">
                  {samples.map((id) => {
                    const meta = SAMPLE_JOBS[id];
                    return (
                      <li key={id}>
                        <button
                          type="button"
                          className="sample-row"
                          onClick={() => onCompileSample(id)}
                          disabled={locked}
                          data-testid={`quick-compile-${id}`}
                        >
                          <span className="sample-title">{meta.title}</span>
                          <span className="sample-parts">{meta.parts}</span>
                          <span className="sample-shows">{meta.shows}</span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              ) : (
                <p className="launch-muted">
                  Sample jobs appear here once the engine is connected.
                </p>
              )}
            </>
          )}
        </section>

        <aside className="launch-route" aria-label="What happens to your files">
          <h2 className="launch-route-title">What happens to your files</h2>
          <ol className="route-list">
            {ROUTE_STEPS.map((step, i) => (
              <li key={step.title} className="route-step">
                <span className="route-num" aria-hidden="true">
                  {i + 1}
                </span>
                <div>
                  <div className="route-step-title">{step.title}</div>
                  <div className="route-step-detail">{step.detail}</div>
                </div>
              </li>
            ))}
          </ol>
          <p className="route-note">
            A part only shows as verified when its simulation passes. Everything else is flagged
            for a person to review.
          </p>
        </aside>
      </div>
    </div>
  );
};
