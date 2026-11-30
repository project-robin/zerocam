import React from 'react';
import type {
  BodyFeatures,
  CamResult,
  CompileManifest,
  PartPolicyDecision,
  PartQuote,
  VerificationReport,
} from '../types/manifest';
import {
  aggregateBodyVerifyStatus,
  fmtCurrency,
  fmtCycle,
  fmtCycleTitle,
  formatCotsCategory,
  isCotsDecision,
  resolveCycleTimeSec,
  type NormalizedMove,
} from '../utils/manifestHelpers';
import { formatProcessDisplay } from './AssemblyTree';
import { DrexTab } from './DrexTab';
import { VerifyTab } from './VerifyTab';
import { SetupSheetTab } from './SetupSheetTab';
import { FaiTab } from './FaiTab';
import { QuoteTab } from './QuoteTab';

export type InspectorTabId = 'drex' | 'verify' | 'setup' | 'fai' | 'quote';

interface InspectorPanelProps {
  manifest: CompileManifest | null;
  selectedBody: BodyFeatures | null;
  selectedDecision: PartPolicyDecision | null;
  selectedCam: CamResult | null;
  selectedVerifications: VerificationReport[];
  selectedMoves: NormalizedMove[];
  selectedPartQuote: PartQuote | null;
  selectedSetup: string;
  onSelectSetup: (setupId: string) => void;
  showHeatmap: boolean;
  hasHeatmap: boolean;
  onToggleHeatmap: () => void;
  activeTab: InspectorTabId;
  onTabChange: (tab: InspectorTabId) => void;
  activeMoveIndex: number;
  onSelectMoveIndex: (idx: number) => void;
  onSelectBodyName: (bodyName: string) => void;
}

export const InspectorPanel: React.FC<InspectorPanelProps> = ({
  manifest,
  selectedBody,
  selectedDecision,
  selectedCam,
  selectedVerifications,
  selectedMoves,
  selectedPartQuote,
  selectedSetup,
  onSelectSetup,
  showHeatmap,
  hasHeatmap,
  onToggleHeatmap,
  activeTab,
  onTabChange,
  activeMoveIndex,
  onSelectMoveIndex,
  onSelectBodyName,
}) => {
  const isCots = isCotsDecision(selectedDecision);
  const isRejected =
    !isCots &&
    (Boolean(selectedCam?.dfm_rejection?.rejected) ||
      selectedDecision?.is_machinable === false ||
      selectedCam?.status === 'rejected');
  const verState = aggregateBodyVerifyStatus(selectedVerifications);
  const partCat =
    selectedDecision?.part_category || selectedDecision?.drex_decision?.part_category;
  const canonicalCycleSec =
    !isCots && !isRejected ? resolveCycleTimeSec(selectedPartQuote, selectedCam) : undefined;

  const cotsItem = manifest?.quote?.cots_bom?.find(
    (c) => c.body_name === selectedBody?.name || (selectedBody?.body_id && c.body_id === selectedBody.body_id)
  );
  const postLabel = (selectedCam?.post_processor || manifest?.post_processor || 'fanuc').toUpperCase();
  const setupsCount = selectedCam?.setups?.length ?? selectedDecision?.setup_count ?? 1;

  const bannerTone = isCots
    ? 'is-cots'
    : isRejected || verState === 'fail'
      ? 'is-bad'
      : selectedDecision?.escalation_required || verState === 'unknown'
        ? 'is-warn'
        : 'is-ok';

  const statusText = isCots
    ? "Buy, don't make"
    : isRejected
      ? 'Redesign needed'
      : verState === 'fail'
        ? 'Not verified'
        : selectedDecision?.escalation_required
          ? 'Needs review'
          : verState === 'unknown'
            ? 'Not simulated'
            : 'Verified';

  const certHash = selectedVerifications.find((v) => v.passed && v.certificate_hash)?.certificate_hash;
  const stampDetail = isCots
    ? 'Standard hardware'
    : isRejected
      ? 'Cannot be machined as drawn'
      : verState === 'pass' && certHash
        ? `Certificate ${certHash.slice(0, 8)}`
        : verState === 'fail'
          ? 'Simulation found problems'
          : 'Check before release';

  const topSavings = selectedDecision?.redesign_recommendations?.[0]?.estimated_savings_usd_per_unit;

  const summarySentence = isCots
    ? `Standard commercial hardware (${formatCotsCategory(partCat).replace(/^COTS[:\s]+/i, '')}). Priced directly in Purchased hardware.`
    : isRejected
      ? `Blocked from standard 3-axis machining due to geometry limits.${topSavings ? ` Redesign saves ~${fmtCurrency(topSavings, 2)}/unit.` : ' See Overview for redesign options.'}`
      : verState === 'pass'
        ? `${formatProcessDisplay(selectedDecision?.process, partCat)} in ${selectedDecision?.material_name || selectedDecision?.material_id || 'specified alloy'}, verified with zero collisions.`
        : `${formatProcessDisplay(selectedDecision?.process, partCat)} routed and priced. Review flags in Overview before releasing.`;

  return (
    <aside className="panel panel-right" data-testid="inspector-panel">
      {selectedBody && (
        <div className={`verdict-banner ${bannerTone}`}>
          <div className="verdict-head">
            <span className="verdict-part-name" title={selectedBody.name}>
              {selectedBody.name}
            </span>
            <span
              key={`${selectedBody.name}-${statusText}`}
              className={`verdict-stamp ${bannerTone}`}
              data-testid="verdict-stamp"
            >
              <span className="verdict-stamp-word">{statusText}</span>
              <span className="verdict-stamp-detail">{stampDetail}</span>
            </span>
          </div>

          <p className="verdict-summary">{summarySentence}</p>

          <div className="verdict-stats">
            <div className="verdict-stat-cell">
              <span className="kv-label">Unit price</span>
              <span className="verdict-stat-val">
                {isCots
                  ? fmtCurrency(cotsItem?.unit_cost_usd ?? selectedDecision?.cots_unit_cost_usd, 2)
                  : isRejected
                    ? 'Not quoted'
                    : fmtCurrency(selectedPartQuote?.unit_price_usd, 2)}
              </span>
            </div>
            <div className="verdict-stat-cell">
              <span className="kv-label">Machine time</span>
              <span className="verdict-stat-val" title={fmtCycleTitle(canonicalCycleSec)}>
                {isCots ? 'Off-the-shelf' : isRejected ? '—' : fmtCycle(canonicalCycleSec)}
              </span>
            </div>
            <div className="verdict-stat-cell">
              <span className="kv-label">{isCots ? 'Category' : 'Material'}</span>
              <span className="verdict-stat-val">
                {isCots
                  ? formatCotsCategory(partCat).replace(/^COTS[:\s]+/i, '')
                  : selectedDecision?.material_id || '—'}
              </span>
            </div>
            <div className="verdict-stat-cell">
              <span className="kv-label">{isCots ? 'Vendor' : 'Setups'}</span>
              <span className="verdict-stat-val">
                {isCots
                  ? cotsItem?.vendor_hint || 'McMaster-Carr'
                  : isRejected
                    ? '0 setups'
                    : `${setupsCount} (${postLabel})`}
              </span>
            </div>
          </div>
        </div>
      )}

      <div className="tab-bar" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'drex'}
          className={`tab-btn ${activeTab === 'drex' ? 'is-active' : ''}`}
          onClick={() => onTabChange('drex')}
          data-testid="tab-drex"
          title="Part overview, drawings, and AI decision (Shortcut: 1)"
        >
          Overview
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'verify'}
          className={`tab-btn ${activeTab === 'verify' ? 'is-active' : ''}`}
          onClick={() => onTabChange('verify')}
          data-testid="tab-verify"
          title="3D collision proof and cutting physics (Shortcut: 2)"
        >
          3D Proof
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'setup'}
          className={`tab-btn ${activeTab === 'setup' ? 'is-active' : ''}`}
          onClick={() => onTabChange('setup')}
          data-testid="tab-setup"
          title="Machinist setup sheet and tool table (Shortcut: 3)"
        >
          Shop Setup
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'fai'}
          className={`tab-btn ${activeTab === 'fai' ? 'is-active' : ''}`}
          onClick={() => onTabChange('fai')}
          data-testid="tab-fai"
          title="AS9102 quality inspection plan (Shortcut: 4)"
        >
          Quality Check
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'quote'}
          className={`tab-btn ${activeTab === 'quote' ? 'is-active' : ''}`}
          onClick={() => onTabChange('quote')}
          data-testid="tab-quote"
          title="Pricing, COTS hardware, and NC downloads (Shortcut: 5)"
        >
          Quote &amp; Files
        </button>
      </div>

      <div className="panel-scroll">
        {activeTab === 'drex' && (
          <DrexTab manifest={manifest} body={selectedBody} decision={selectedDecision} />
        )}
        {activeTab === 'verify' && (
          <VerifyTab
            decision={selectedDecision}
            verifications={selectedVerifications}
            moves={selectedMoves}
            activeMoveIndex={activeMoveIndex}
            onSelectMoveIndex={onSelectMoveIndex}
            showHeatmap={showHeatmap}
            hasHeatmap={hasHeatmap}
            onToggleHeatmap={onToggleHeatmap}
          />
        )}
        {activeTab === 'setup' && (
          <SetupSheetTab
            manifest={manifest}
            body={selectedBody}
            decision={selectedDecision}
            cam={selectedCam}
            partQuote={selectedPartQuote}
            verifications={selectedVerifications}
            selectedSetup={selectedSetup}
            onSelectSetup={onSelectSetup}
          />
        )}
        {activeTab === 'fai' && <FaiTab manifest={manifest} selectedBody={selectedBody} />}
        {activeTab === 'quote' && (
          <QuoteTab
            manifest={manifest}
            selectedBody={selectedBody}
            partQuote={selectedPartQuote}
            onSelectBodyName={onSelectBodyName}
          />
        )}
      </div>
    </aside>
  );
};
