import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  compileFixture,
  compileUploadedFiles,
  fetchFixtures,
  fetchHealth,
} from './api/client';
import type {
  CompileManifest,
  FixtureEntry,
  HealthResponse,
  PostProcessorId,
} from './types/manifest';
import {
  extractNormalizedMoves,
  findCamForBody,
  findDecisionForBody,
  findDeviationHeatmapPath,
  findPartQuoteForBody,
  findVerificationsForBody,
} from './utils/manifestHelpers';
import { TopBar } from './components/TopBar';
import { AssemblyTree } from './components/AssemblyTree';
import { Viewport3D } from './components/Viewport3D';
import { InspectorPanel, type InspectorTabId } from './components/InspectorPanel';
import { LaunchScreen } from './components/LaunchScreen';
import { sampleTitle } from './utils/sampleJobs';

export const App: React.FC = () => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [fixtures, setFixtures] = useState<FixtureEntry[]>([]);
  const [selectedFixtureId, setSelectedFixtureId] = useState<string>('');
  const [postProcessor, setPostProcessor] = useState<PostProcessorId>('fanuc');
  const [uploadedFiles, setUploadedFiles] = useState<File[]>([]);
  const [useDrex, setUseDrex] = useState(true);

  const [isCompiling, setIsCompiling] = useState(false);
  const [compileElapsedSec, setCompileElapsedSec] = useState(0);
  const [compileError, setCompileError] = useState<string | null>(null);
  const [manifest, setManifest] = useState<CompileManifest | null>(null);

  const [selectedBodyIndex, setSelectedBodyIndex] = useState(0);
  const [selectedSetup, setSelectedSetup] = useState<string>('ALL');
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [activeTab, setActiveTab] = useState<InspectorTabId>('drex');
  const [activeMoveIndex, setActiveMoveIndex] = useState(0);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();

    fetchHealth(controller.signal)
      .then((h) => {
        setHealth(h);
        setHealthError(null);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setHealthError(err instanceof Error ? err.message : 'Health check failed');
      });

    fetchFixtures(controller.signal)
      .then((res) => {
        const list = res.fixtures || [];
        setFixtures(list);
        if (list.length > 0) {
          setSelectedFixtureId((prev) => prev || list[0].id);
        }
      })
      .catch(() => {
        // Handled cleanly via API health status & empty fixture state
      });

    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!isCompiling) return;
    const start = performance.now();
    setCompileElapsedSec(0);
    const id = window.setInterval(() => {
      setCompileElapsedSec((performance.now() - start) / 1000);
    }, 100);
    return () => window.clearInterval(id);
  }, [isCompiling]);

  // Global keyboard shortcuts: 1..5 switch inspector tabs when an assembly is open
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!manifest) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.key === '1') setActiveTab('drex');
      else if (e.key === '2') setActiveTab('verify');
      else if (e.key === '3') setActiveTab('setup');
      else if (e.key === '4') setActiveTab('fai');
      else if (e.key === '5') setActiveTab('quote');
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [manifest]);

  const runCompile = async (overrideFixtureId?: string, overrideFiles?: File[]) => {
    if (isCompiling) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    if (overrideFixtureId) {
      setUploadedFiles([]);
      setSelectedFixtureId(overrideFixtureId);
    } else if (overrideFiles && overrideFiles.length > 0) {
      setUploadedFiles(overrideFiles);
    }

    const filesToUse = overrideFiles ?? (overrideFixtureId ? [] : uploadedFiles);
    const fixtureToUse = overrideFixtureId ?? selectedFixtureId;

    setIsCompiling(true);
    setCompileError(null);

    try {
      const result =
        filesToUse.length > 0
          ? await compileUploadedFiles(filesToUse, undefined, postProcessor, drexOn, controller.signal)
          : await compileFixture(fixtureToUse, postProcessor, drexOn, controller.signal);

      setManifest(result);
      setSelectedBodyIndex(0);
      setSelectedSetup('ALL');
      setShowHeatmap(false);
      setActiveMoveIndex(0);
    } catch (err: unknown) {
      if (controller.signal.aborted) return;
      setCompileError(err instanceof Error ? err.message : 'Compilation failed');
    } finally {
      if (!controller.signal.aborted) {
        setIsCompiling(false);
      }
    }
  };

  const drexAvailable = Boolean(health?.nace_configured);
  const drexOn = drexAvailable && useDrex;
  const compileLabel =
    uploadedFiles.length > 0
      ? `${uploadedFiles.length} uploaded file${uploadedFiles.length > 1 ? 's' : ''}`
      : sampleTitle(selectedFixtureId).toLowerCase();

  const bodies = manifest?.assembly?.bodies || [];
  const safeBodyIndex = bodies.length > 0 ? Math.min(selectedBodyIndex, bodies.length - 1) : 0;
  const selectedBody = bodies[safeBodyIndex] || null;

  const selectedDecision = findDecisionForBody(
    manifest,
    selectedBody?.name || null,
    selectedBody?.body_id || null,
    safeBodyIndex
  );
  const selectedCam = findCamForBody(
    manifest,
    selectedBody?.name || null,
    selectedBody?.body_id || null,
    safeBodyIndex
  );
  const selectedVerifications = findVerificationsForBody(
    manifest,
    selectedBody?.name || null,
    selectedBody?.body_id || null,
    safeBodyIndex
  );
  const selectedPartQuote = findPartQuoteForBody(
    manifest,
    selectedBody?.name || null,
    selectedBody?.body_id || null,
    safeBodyIndex
  );

  const selectedMoves = useMemo(
    () => extractNormalizedMoves(selectedCam, selectedVerifications, selectedSetup),
    [selectedCam, selectedVerifications, selectedSetup]
  );

  const hasHeatmap = useMemo(
    () =>
      Boolean(
        findDeviationHeatmapPath(manifest, selectedBody, selectedVerifications, selectedSetup)
      ),
    [manifest, selectedBody, selectedVerifications, selectedSetup]
  );

  const handleSelectBodyIndex = (idx: number) => {
    setSelectedBodyIndex(idx);
    setSelectedSetup('ALL');
    setActiveMoveIndex(0);
  };

  const handleSelectBodyName = (bodyName: string) => {
    const idx = bodies.findIndex((b) => b.name === bodyName);
    if (idx >= 0) {
      handleSelectBodyIndex(idx);
    }
  };

  return (
    <div className="workbench-shell">
      <TopBar
        health={health}
        healthError={healthError}
        fixtures={fixtures}
        selectedFixtureId={selectedFixtureId}
        onSelectFixture={setSelectedFixtureId}
        postProcessor={postProcessor}
        onSelectPostProcessor={setPostProcessor}
        uploadedFiles={uploadedFiles}
        onFilesSelected={(files) => setUploadedFiles(files)}
        onClearUploads={() => setUploadedFiles([])}
        onCompile={() => runCompile()}
        isCompiling={isCompiling}
        compileElapsedSec={compileElapsedSec}
        compileError={compileError}
        onDismissError={() => setCompileError(null)}
        manifest={manifest}
        useDrex={useDrex}
        drexAvailable={drexAvailable}
        onToggleDrex={setUseDrex}
        compileLabel={compileLabel}
      />

      <main className={`workbench-main ${manifest ? '' : 'is-launch'}`}>
        {!manifest && (
          <LaunchScreen
            fixtures={fixtures}
            engineOnline={Boolean(health) && !healthError}
            engineError={healthError}
            postProcessor={postProcessor}
            onSelectPostProcessor={setPostProcessor}
            useDrex={useDrex}
            drexAvailable={drexAvailable}
            onToggleDrex={setUseDrex}
            isCompiling={isCompiling}
            compileElapsedSec={compileElapsedSec}
            compileLabel={compileLabel}
            compileError={compileError}
            onDismissError={() => setCompileError(null)}
            onCompileSample={(id) => runCompile(id)}
            onCompileFiles={(files) => runCompile(undefined, files)}
          />
        )}
        {manifest && (
          <AssemblyTree
            manifest={manifest}
            selectedBodyIndex={safeBodyIndex}
            onSelectBody={handleSelectBodyIndex}
          />
        )}

        <Viewport3D
          manifest={manifest}
          onDropFiles={(files) => runCompile(undefined, files)}
          selectedBodyIndex={safeBodyIndex}
          selectedBody={selectedBody}
          selectedDecision={selectedDecision}
          selectedCam={selectedCam}
          selectedVerifications={selectedVerifications}
          selectedSetup={selectedSetup}
          onSelectSetup={(setupId) => {
            setSelectedSetup(setupId);
            setActiveMoveIndex(0);
          }}
          showHeatmap={showHeatmap}
          onToggleHeatmap={() => setShowHeatmap((v) => !v)}
          activeMoveIndex={activeMoveIndex}
          onMoveIndexChange={setActiveMoveIndex}
        />

        {manifest && (
          <InspectorPanel
            manifest={manifest}
            selectedBody={selectedBody}
            selectedDecision={selectedDecision}
            selectedCam={selectedCam}
            selectedVerifications={selectedVerifications}
            selectedMoves={selectedMoves}
            selectedPartQuote={selectedPartQuote}
            selectedSetup={selectedSetup}
            onSelectSetup={(setupId) => {
              setSelectedSetup(setupId);
              setActiveMoveIndex(0);
            }}
            showHeatmap={showHeatmap}
            hasHeatmap={hasHeatmap}
            onToggleHeatmap={() => setShowHeatmap((v) => !v)}
            activeTab={activeTab}
            onTabChange={setActiveTab}
            activeMoveIndex={activeMoveIndex}
            onSelectMoveIndex={setActiveMoveIndex}
            onSelectBodyName={handleSelectBodyName}
          />
        )}
      </main>
    </div>
  );
};
