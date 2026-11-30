import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import { fetchDeviationHeatmap, resolveArtifactUrl } from '../api/client';
import type {
  BodyFeatures,
  CamResult,
  CompileManifest,
  DeviationHeatmapData,
  FixtureEntry,
  PartPolicyDecision,
  VerificationReport,
} from '../types/manifest';
import {
  extractNormalizedMoves,
  findDeviationHeatmapPath,
  findStlUrlForBody,
  fmtNum,
  formatCotsCategory,
  getBodyBBox,
  getKeepoutZ,
  getStockBBox,
  isCotsDecision,
  type NormalizedMove,
} from '../utils/manifestHelpers';

interface Viewport3DProps {
  manifest: CompileManifest | null;
  fixtures: FixtureEntry[];
  isCompiling: boolean;
  compileElapsedSec: number;
  onQuickCompileFixture: (fixtureId: string) => void;
  onDropFiles: (files: File[]) => void;
  selectedBodyIndex: number;
  selectedBody: BodyFeatures | null;
  selectedDecision: PartPolicyDecision | null;
  selectedCam: CamResult | null;
  selectedVerifications: VerificationReport[];
  selectedSetup: string;
  onSelectSetup: (setupId: string) => void;
  showHeatmap: boolean;
  onToggleHeatmap: () => void;
  activeMoveIndex: number;
  onMoveIndexChange: (index: number) => void;
}

type CameraPreset = 'Iso' | 'Top' | 'Front' | 'Right' | 'Fit';
type PlaybackSpeed = 1 | 5 | 20;

const COLOR_Rapid = new THREE.Color('#D93829');
const COLOR_Feed = new THREE.Color('#137A4B');
const COLOR_Plunge = new THREE.Color('#C87600');

const COLOR_HM_EXCESS = new THREE.Color('#2563EB');
const COLOR_HM_EXCESS_DEEP = new THREE.Color('#1D4ED8');
const COLOR_HM_INTOL = new THREE.Color('#16794B');
const COLOR_HM_GOUGE = new THREE.Color('#DC2626');
const COLOR_HM_GOUGE_DEEP = new THREE.Color('#991B1B');

const FIXTURE_LABELS: Record<string, { title: string; subtitle: string }> = {
  rfq_simple_bracket: {
    title: 'Simple Bracket (1 part)',
    subtitle: '6061-T6 aluminum bracket with milled pocket and holes',
  },
  rfq_brutal_assembly: {
    title: 'Brutal Assembly (4 parts)',
    subtitle: '3-axis mill, lathe shaft, laser plate, and DFM-blocked housing',
  },
  rfq_external_sample: {
    title: 'External STEP Sample',
    subtitle: 'Public multi-feature mechanical CAD benchmark',
  },
  rfq_realworld_gauntlet: {
    title: 'Real-World Gauntlet (5 parts)',
    subtitle: 'Multi-setup brackets, valve body, pump shaft, and 5-axis hub',
  },
  rfq_multipage_pdf: {
    title: 'Multi-Page PDF Assembly',
    subtitle: 'Multi-part STEP assembly with 2D engineering drawings',
  },
};

function createPointCircleTexture(): THREE.CanvasTexture {
  const size = 32;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, size, size);
    ctx.beginPath();
    ctx.arc(size / 2, size / 2, size * 0.44, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function disposeObjectTree(obj: THREE.Object3D, preserveGeometries?: Set<THREE.BufferGeometry>) {
  obj.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (mesh.geometry && (!preserveGeometries || !preserveGeometries.has(mesh.geometry))) {
      mesh.geometry.dispose();
    }
    const mat = (mesh as unknown as { material?: THREE.Material | THREE.Material[] }).material;
    if (mat) {
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else mat.dispose();
    }
  });
}

function buildBoxEdgesFromBBox(
  xmin: number,
  xmax: number,
  ymin: number,
  ymax: number,
  zmin: number,
  zmax: number,
  fillColor: number,
  fillOpacity: number,
  edgeColor: number,
  edgeOpacity = 0.55
): THREE.Group {
  const group = new THREE.Group();
  const dx = Math.max(0.5, xmax - xmin);
  const dy = Math.max(0.5, ymax - ymin);
  const dz = Math.max(0.5, zmax - zmin);
  const cx = (xmin + xmax) * 0.5;
  const cy = (ymin + ymax) * 0.5;
  const cz = (zmin + zmax) * 0.5;

  const boxGeo = new THREE.BoxGeometry(dx, dy, dz);
  const fillMat = new THREE.MeshBasicMaterial({
    color: fillColor,
    transparent: true,
    opacity: fillOpacity,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const fillMesh = new THREE.Mesh(boxGeo, fillMat);
  fillMesh.position.set(cx, cy, cz);
  group.add(fillMesh);

  const edgeGeo = new THREE.EdgesGeometry(boxGeo);
  const edgeMat = new THREE.LineBasicMaterial({
    color: edgeColor,
    transparent: true,
    opacity: edgeOpacity,
  });
  const edges = new THREE.LineSegments(edgeGeo, edgeMat);
  edges.position.set(cx, cy, cz);
  group.add(edges);

  return group;
}

export const Viewport3D: React.FC<Viewport3DProps> = ({
  manifest,
  fixtures,
  isCompiling,
  compileElapsedSec,
  onQuickCompileFixture,
  onDropFiles,
  selectedBodyIndex,
  selectedBody,
  selectedDecision,
  selectedCam,
  selectedVerifications,
  selectedSetup,
  onSelectSetup,
  showHeatmap,
  onToggleHeatmap,
  activeMoveIndex,
  onMoveIndexChange,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const dropInputRef = useRef<HTMLInputElement | null>(null);

  const [showPart, setShowPart] = useState(true);
  const [showStock, setShowStock] = useState(true);
  const [showKeepout, setShowKeepout] = useState(true);
  const [showToolpath, setShowToolpath] = useState(true);
  const [showTrunnion, setShowTrunnion] = useState(true);
  const [showAllBodies, setShowAllBodies] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);

  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState<PlaybackSpeed>(1);
  const [stlReloadTick, setStlReloadTick] = useState(0);
  const [heatmapData, setHeatmapData] = useState<DeviationHeatmapData | null>(null);
  const [heatmapLoading, setHeatmapLoading] = useState(false);
  const [trihedronAxes, setTrihedronAxes] = useState<{
    x: [number, number];
    y: [number, number];
    z: [number, number];
  }>({ x: [18, 0], y: [-10, -10], z: [0, -18] });

  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);

  const launchDatumRef = useRef<THREE.Group | null>(null);
  const partGroupRef = useRef<THREE.Group | null>(null);
  const heatmapGroupRef = useRef<THREE.Group | null>(null);
  const stockGroupRef = useRef<THREE.Group | null>(null);
  const keepoutGroupRef = useRef<THREE.Group | null>(null);
  const trunnionGroupRef = useRef<THREE.Group | null>(null);
  const twpGridGroupRef = useRef<THREE.Group | null>(null);
  const toolpathGroupRef = useRef<THREE.Group | null>(null);
  const cutterGroupRef = useRef<THREE.Group | null>(null);
  const activeTrailRef = useRef<THREE.LineSegments | null>(null);
  const gridRef = useRef<THREE.GridHelper | null>(null);
  const pointTexRef = useRef<THREE.CanvasTexture | null>(null);

  const stlCacheRef = useRef<Map<string, THREE.BufferGeometry>>(new Map());
  const stlFailedRef = useRef<Set<string>>(new Set());
  const heatmapCacheRef = useRef<Map<string, DeviationHeatmapData>>(new Map());

  const indexedPlanes = useMemo(() => {
    const first = selectedCam?.setups?.[0];
    return first?.indexed_planes || [];
  }, [selectedCam]);

  const is3Plus2 = useMemo(
    () =>
      indexedPlanes.length > 0 ||
      (selectedCam?.process || '').toLowerCase().includes('3plus2'),
    [indexedPlanes, selectedCam]
  );

  const setupPills = useMemo(() => {
    if (indexedPlanes.length > 0) {
      return indexedPlanes.map((p) => ({
        setupId: p.plane_id,
        wcs: `B${Math.round(p.b_deg)}° C${Math.round(p.c_deg)}°`,
        axis: p.twp_code || 'G54',
        jaw: `3+2 Plane ${p.plane_id}`,
      }));
    }
    return (selectedCam?.setups || []).map((s, i) => ({
      setupId: s.setup_id || `OP${(i + 1) * 10}`,
      wcs: s.wcs || s.work_offset || `G${54 + i}`,
      axis: s.orientation_axis || '+Z',
      jaw: s.jaw_orientation || '',
    }));
  }, [selectedCam, indexedPlanes]);

  const heatmapPath = useMemo(
    () => findDeviationHeatmapPath(manifest, selectedBody, selectedVerifications, selectedSetup),
    [manifest, selectedBody, selectedVerifications, selectedSetup]
  );

  useEffect(() => {
    setIsPlaying(false);
    onMoveIndexChange(0);
  }, [manifest?.job_id, selectedBodyIndex, selectedSetup]);

  const moves: NormalizedMove[] = useMemo(
    () => extractNormalizedMoves(selectedCam, selectedVerifications, selectedSetup),
    [selectedCam, selectedVerifications, selectedSetup]
  );

  const clampedMoveIndex =
    moves.length > 0 ? Math.min(Math.max(0, activeMoveIndex), moves.length - 1) : 0;
  const activeMove = moves[clampedMoveIndex] || null;
  const isCots = isCotsDecision(selectedDecision);
  const dfmRejection =
    !isCots && selectedCam?.dfm_rejection?.rejected ? selectedCam.dfm_rejection : null;

  // Fetch deviation heatmap JSON when enabled
  useEffect(() => {
    if (!showHeatmap || !manifest || !heatmapPath) {
      setHeatmapData(null);
      setHeatmapLoading(false);
      return;
    }

    const files = manifest.artifacts?.files || [];
    const resolvedUrl = resolveArtifactUrl(manifest.job_id, heatmapPath, files);
    const cached = heatmapCacheRef.current.get(resolvedUrl);
    if (cached) {
      setHeatmapData(cached);
      setHeatmapLoading(false);
      return;
    }

    const controller = new AbortController();
    setHeatmapLoading(true);
    fetchDeviationHeatmap(manifest.job_id, heatmapPath, files, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          heatmapCacheRef.current.set(resolvedUrl, data);
          setHeatmapData(data);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setHeatmapData(null);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setHeatmapLoading(false);
        }
      });

    return () => controller.abort();
  }, [showHeatmap, manifest?.job_id, heatmapPath]);

  // Keyboard shortcuts: Space (play/pause), ArrowLeft / ArrowRight (step)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (moves.length === 0) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || tag === 'BUTTON') return;
      if (e.code === 'Space') {
        e.preventDefault();
        if (clampedMoveIndex >= moves.length - 1) onMoveIndexChange(0);
        setIsPlaying((p) => !p);
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        setIsPlaying(false);
        onMoveIndexChange(Math.min(moves.length - 1, clampedMoveIndex + 1));
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        setIsPlaying(false);
        onMoveIndexChange(Math.max(0, clampedMoveIndex - 1));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [moves.length, clampedMoveIndex]);

  // Initialize Three.js WebGL scene once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    sceneRef.current = scene;

    const width = container.clientWidth || 800;
    const height = container.clientHeight || 600;

    const camera = new THREE.PerspectiveCamera(40, width / height, 0.5, 5000);
    camera.up.set(0, 0, 1);
    camera.position.set(130, -130, 105);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.setClearColor(0x000000, 0);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0, -10);
    controls.update();
    controlsRef.current = controls;

    // Daylight CAD studio lighting tuned for #E7ECF2 stage
    const hemi = new THREE.HemisphereLight('#ffffff', '#cbd5e1', 1.25);
    scene.add(hemi);
    const keyLight = new THREE.DirectionalLight('#ffffff', 1.35);
    keyLight.position.set(140, -160, 220);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight('#dbeafe', 0.65);
    fillLight.position.set(-160, 120, 90);
    scene.add(fillLight);
    const rimLight = new THREE.DirectionalLight('#94a3b8', 0.45);
    rimLight.position.set(0, 180, -80);
    scene.add(rimLight);

    const grid = new THREE.GridHelper(320, 32, '#BFC9D6', '#D5DDE7');
    grid.rotation.x = Math.PI / 2;
    grid.position.z = -24;
    scene.add(grid);
    gridRef.current = grid;

    const axes = new THREE.AxesHelper(22);
    scene.add(axes);

    const launchGroup = new THREE.Group();
    const datumWire = buildBoxEdgesFromBBox(-36, 36, -24, 24, -18, 6, 0x0e6ba8, 0.05, 0x8ea3b8, 0.35);
    launchGroup.add(datumWire);
    scene.add(launchGroup);
    launchDatumRef.current = launchGroup;

    const partGroup = new THREE.Group();
    const heatmapGroup = new THREE.Group();
    const stockGroup = new THREE.Group();
    const keepoutGroup = new THREE.Group();
    const trunnionGroup = new THREE.Group();
    const twpGridGroup = new THREE.Group();
    const toolpathGroup = new THREE.Group();
    scene.add(
      partGroup,
      heatmapGroup,
      stockGroup,
      keepoutGroup,
      trunnionGroup,
      twpGridGroup,
      toolpathGroup
    );
    partGroupRef.current = partGroup;
    heatmapGroupRef.current = heatmapGroup;
    stockGroupRef.current = stockGroup;
    keepoutGroupRef.current = keepoutGroup;
    trunnionGroupRef.current = trunnionGroup;
    twpGridGroupRef.current = twpGridGroup;
    toolpathGroupRef.current = toolpathGroup;

    pointTexRef.current = createPointCircleTexture();

    // Carbide endmill tuned for daylight stage
    const cutterGroup = new THREE.Group();
    const fluteGeo = new THREE.CylinderGeometry(3, 3, 14, 24);
    fluteGeo.rotateX(Math.PI / 2);
    fluteGeo.translate(0, 0, 7);
    const fluteMat = new THREE.MeshStandardMaterial({
      color: '#475569',
      metalness: 0.65,
      roughness: 0.25,
      transparent: true,
      opacity: 0.72,
    });
    cutterGroup.add(new THREE.Mesh(fluteGeo, fluteMat));

    const shankGeo = new THREE.CylinderGeometry(3.8, 3.8, 14, 24);
    shankGeo.rotateX(Math.PI / 2);
    shankGeo.translate(0, 0, 21);
    const shankMat = new THREE.MeshStandardMaterial({
      color: '#1E293B',
      metalness: 0.55,
      roughness: 0.35,
      transparent: true,
      opacity: 0.85,
    });
    cutterGroup.add(new THREE.Mesh(shankGeo, shankMat));

    const tipRingGeo = new THREE.RingGeometry(2.5, 3.4, 28);
    const tipRingMat = new THREE.MeshBasicMaterial({
      color: '#0E6BA8',
      side: THREE.DoubleSide,
    });
    const tipRing = new THREE.Mesh(tipRingGeo, tipRingMat);
    tipRing.position.z = 0.08;
    cutterGroup.add(tipRing);

    cutterGroup.visible = false;
    scene.add(cutterGroup);
    cutterGroupRef.current = cutterGroup;

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(1, Math.floor(entry.contentRect.width));
        const h = Math.max(1, Math.floor(entry.contentRect.height));
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    resizeObserver.observe(container);

    let rafId = 0;
    const invQuat = new THREE.Quaternion();
    const vx = new THREE.Vector3();
    const vy = new THREE.Vector3();
    const vz = new THREE.Vector3();
    let frameCounter = 0;
    const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      if (launchGroup.visible && !reducedMotion) {
        launchGroup.rotation.z += 0.0018;
      }
      controls.update();
      renderer.render(scene, camera);

      frameCounter++;
      if (frameCounter % 3 === 0) {
        invQuat.copy(camera.quaternion).invert();
        vx.set(1, 0, 0).applyQuaternion(invQuat);
        vy.set(0, 1, 0).applyQuaternion(invQuat);
        vz.set(0, 0, 1).applyQuaternion(invQuat);
        setTrihedronAxes({
          x: [vx.x * 18, -vx.y * 18],
          y: [vy.x * 18, -vy.y * 18],
          z: [vz.x * 18, -vz.y * 18],
        });
      }
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      controls.dispose();
      renderer.dispose();
      pointTexRef.current?.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      stlCacheRef.current.forEach((geo) => geo.dispose());
      stlCacheRef.current.clear();
    };
  }, []);

  useEffect(() => {
    if (launchDatumRef.current) {
      launchDatumRef.current.visible = !manifest;
    }
  }, [manifest]);

  useEffect(() => {
    if (!manifest) return;
    let cancelled = false;
    const loader = new STLLoader();

    for (const body of manifest.assembly.bodies) {
      const url = findStlUrlForBody(manifest, body);
      if (!url || stlCacheRef.current.has(url) || stlFailedRef.current.has(url)) continue;

      loader.load(
        url,
        (geometry) => {
          if (cancelled) {
            geometry.dispose();
            return;
          }
          geometry.computeVertexNormals();
          geometry.computeBoundingBox();
          stlCacheRef.current.set(url, geometry);
          setStlReloadTick((t) => t + 1);
        },
        undefined,
        () => {
          stlFailedRef.current.add(url);
        }
      );
    }

    return () => {
      cancelled = true;
    };
  }, [manifest]);

  const applyCameraPreset = (preset: CameraPreset) => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;

    let cx = 0;
    let cy = 0;
    let cz = -10;
    let span = 80;

    if (preset === 'Fit' && partGroupRef.current) {
      const box = new THREE.Box3();
      if (partGroupRef.current.children.length > 0 && partGroupRef.current.visible) {
        box.expandByObject(partGroupRef.current);
      }
      if (stockGroupRef.current && stockGroupRef.current.children.length > 0 && stockGroupRef.current.visible) {
        box.expandByObject(stockGroupRef.current);
      }
      if (!box.isEmpty()) {
        const center = new THREE.Vector3();
        const size = new THREE.Vector3();
        box.getCenter(center);
        box.getSize(size);
        cx = center.x;
        cy = center.y;
        cz = center.z;
        span = Math.max(size.x, size.y, size.z, 30);
      } else {
        const b = getBodyBBox(selectedBody);
        cx = (b.xmin + b.xmax) * 0.5;
        cy = (b.ymin + b.ymax) * 0.5;
        cz = (b.zmin + b.zmax) * 0.5;
        span = Math.max(b.dx, b.dy, b.dz, 40);
      }
    } else {
      const b = getBodyBBox(selectedBody);
      cx = (b.xmin + b.xmax) * 0.5;
      cy = (b.ymin + b.ymax) * 0.5;
      cz = (b.zmin + b.zmax) * 0.5;
      span = Math.max(b.dx, b.dy, b.dz, 40);
    }

    const dist = span * 1.95;
    controls.target.set(cx, cy, cz);

    switch (preset) {
      case 'Top':
        camera.position.set(cx, cy - 0.05, cz + dist);
        break;
      case 'Front':
        camera.position.set(cx, cy - dist, cz);
        break;
      case 'Right':
        camera.position.set(cx + dist, cy, cz);
        break;
      case 'Fit':
      case 'Iso':
      default:
        camera.position.set(cx + dist * 0.72, cy - dist * 0.72, cz + dist * 0.58);
        break;
    }
    camera.lookAt(controls.target);
    controls.update();
  };

  useEffect(() => {
    const partGroup = partGroupRef.current;
    const stockGroup = stockGroupRef.current;
    const keepoutGroup = keepoutGroupRef.current;
    const grid = gridRef.current;
    if (!partGroup || !stockGroup || !keepoutGroup) return;

    const cachedGeos = new Set(stlCacheRef.current.values());
    disposeObjectTree(partGroup, cachedGeos);
    partGroup.clear();
    disposeObjectTree(stockGroup);
    stockGroup.clear();
    disposeObjectTree(keepoutGroup);
    keepoutGroup.clear();

    if (!manifest || !selectedBody) {
      if (grid) grid.position.z = -24;
      return;
    }

    const bodiesToRender = showAllBodies
      ? manifest.assembly.bodies.map((b, i) => ({ body: b, idx: i }))
      : [{ body: selectedBody, idx: selectedBodyIndex }];

    const dimForHeatmap = showHeatmap && Boolean(heatmapData?.vertices?.length);

    for (const { body, idx } of bodiesToRender) {
      const isSelected = idx === selectedBodyIndex;
      const url = findStlUrlForBody(manifest, body);
      const cachedGeo = url ? stlCacheRef.current.get(url) : undefined;

      if (cachedGeo) {
        let offsetX = 0;
        let offsetY = 0;
        let offsetZ = 0;
        if (body.mcs_translation && body.mcs_bbox?.center && body.bbox?.center) {
          if (!cachedGeo.boundingBox) cachedGeo.computeBoundingBox();
          if (cachedGeo.boundingBox) {
            const gCenter = new THREE.Vector3();
            cachedGeo.boundingBox.getCenter(gCenter);
            const rawCenter = new THREE.Vector3(...body.bbox.center);
            const mcsCenter = new THREE.Vector3(...body.mcs_bbox.center);
            if (gCenter.distanceTo(rawCenter) + 0.5 < gCenter.distanceTo(mcsCenter)) {
              offsetX = body.mcs_translation[0];
              offsetY = body.mcs_translation[1];
              offsetZ = body.mcs_translation[2];
            }
          }
        }

        const mat = new THREE.MeshStandardMaterial({
          color: isSelected ? (dimForHeatmap ? '#64748B' : '#8FA0B2') : '#B0BCC8',
          metalness: 0.42,
          roughness: 0.36,
          transparent: !isSelected || dimForHeatmap,
          opacity: isSelected ? (dimForHeatmap ? 0.68 : 0.96) : 0.28,
        });
        const mesh = new THREE.Mesh(cachedGeo, mat);
        mesh.position.set(offsetX, offsetY, offsetZ);
        partGroup.add(mesh);

        const edgesGeo = new THREE.EdgesGeometry(cachedGeo, 26);
        const edgesMat = new THREE.LineBasicMaterial({
          color: isSelected ? '#2C3744' : '#64748B',
          transparent: true,
          opacity: isSelected ? (dimForHeatmap ? 0.28 : 0.55) : 0.2,
        });
        const edgeLines = new THREE.LineSegments(edgesGeo, edgesMat);
        edgeLines.position.set(offsetX, offsetY, offsetZ);
        partGroup.add(edgeLines);
      } else {
        const b = getBodyBBox(body);
        partGroup.add(
          buildBoxEdgesFromBBox(
            b.xmin,
            b.xmax,
            b.ymin,
            b.ymax,
            b.zmin,
            b.zmax,
            isSelected ? 0x8fa0b2 : 0xb0bcc8,
            isSelected ? 0.35 : 0.16,
            isSelected ? 0x2c3744 : 0x64748b,
            0.55
          )
        );
      }
    }

    const stock = getStockBBox(selectedBody, selectedCam, selectedSetup);
    stockGroup.add(
      buildBoxEdgesFromBBox(
        stock.xmin,
        stock.xmax,
        stock.ymin,
        stock.ymax,
        stock.zmin,
        stock.zmax,
        0x0e6ba8,
        0.04,
        0x687586,
        0.45
      )
    );

    const keepoutZ = getKeepoutZ(selectedBody, selectedCam, selectedSetup);
    keepoutGroup.add(
      buildBoxEdgesFromBBox(
        stock.xmin - 16,
        stock.xmax + 16,
        stock.ymin - 16,
        stock.ymax + 16,
        keepoutZ - 14,
        keepoutZ,
        0xc22e24,
        0.08,
        0xd93829,
        0.45
      )
    );

    if (grid) {
      grid.position.z = Math.min(stock.zmin, keepoutZ - 14) - 0.5;
    }

    // Render 5-Axis B/C Trunnion Platter + Vise + Active TWP Datum Plane when 3+2 is active
    const trunnionGroup = trunnionGroupRef.current;
    const twpGroup = twpGridGroupRef.current;
    if (trunnionGroup) {
      disposeObjectTree(trunnionGroup);
      trunnionGroup.clear();
      if (is3Plus2) {
        const platterMat = new THREE.MeshStandardMaterial({
          color: '#64748B',
          metalness: 0.55,
          roughness: 0.4,
          transparent: true,
          opacity: 0.45,
        });
        const platterR = Math.max(68, Math.hypot(stock.dx, stock.dy) * 0.72);
        const platterGeo = new THREE.CylinderGeometry(platterR, platterR, 10, 40);
        platterGeo.rotateX(Math.PI / 2);
        const platterMesh = new THREE.Mesh(platterGeo, platterMat);
        platterMesh.position.set(0, 0, keepoutZ - 19);
        trunnionGroup.add(platterMesh);

        // Trunnion B-axis side yoke pedestals
        const yokeMat = new THREE.MeshStandardMaterial({
          color: '#334155',
          metalness: 0.5,
          roughness: 0.45,
          transparent: true,
          opacity: 0.4,
        });
        const yokeGeo = new THREE.BoxGeometry(10, 26, 36);
        const yokeLeft = new THREE.Mesh(yokeGeo, yokeMat);
        yokeLeft.position.set(-platterR - 10, 0, keepoutZ - 8);
        const yokeRight = new THREE.Mesh(yokeGeo, yokeMat);
        yokeRight.position.set(platterR + 10, 0, keepoutZ - 8);
        trunnionGroup.add(yokeLeft, yokeRight);

        // 5-Axis self-centering vise jaws
        const jawMat = new THREE.MeshStandardMaterial({
          color: '#475569',
          metalness: 0.5,
          roughness: 0.4,
          transparent: true,
          opacity: 0.5,
        });
        const jawGeo = new THREE.BoxGeometry(stock.dx + 12, 12, 12);
        const jaw1 = new THREE.Mesh(jawGeo, jawMat);
        jaw1.position.set(0, stock.ymin - 6, keepoutZ - 6);
        const jaw2 = new THREE.Mesh(jawGeo, jawMat);
        jaw2.position.set(0, stock.ymax + 6, keepoutZ - 6);
        trunnionGroup.add(jaw1, jaw2);
      }
    }

    if (twpGroup) {
      disposeObjectTree(twpGroup);
      twpGroup.clear();
      if (is3Plus2) {
        const activePlane =
          indexedPlanes.find((p) => p.plane_id === selectedSetup) ||
          indexedPlanes.find((p) => p.b_deg > 1e-3) ||
          indexedPlanes[0];
        if (activePlane) {
          const q = new THREE.Quaternion();
          const qZ = new THREE.Quaternion().setFromAxisAngle(
            new THREE.Vector3(0, 0, 1),
            (-activePlane.c_deg * Math.PI) / 180
          );
          const qY = new THREE.Quaternion().setFromAxisAngle(
            new THREE.Vector3(0, 1, 0),
            (activePlane.b_deg * Math.PI) / 180
          );
          q.multiplyQuaternions(qZ, qY);
          const twpPlane = new THREE.Group();
          twpPlane.quaternion.copy(q);
          const twpAxes = new THREE.AxesHelper(28);
          const twpRingGeo = new THREE.RingGeometry(24, 25.5, 48);
          const twpRingMat = new THREE.MeshBasicMaterial({
            color: '#0E6BA8',
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.65,
          });
          twpPlane.add(twpAxes, new THREE.Mesh(twpRingGeo, twpRingMat));
          twpGroup.add(twpPlane);
        }
      }
    }
  }, [
    manifest,
    selectedBody,
    selectedBodyIndex,
    selectedCam,
    selectedSetup,
    showAllBodies,
    showHeatmap,
    heatmapData,
    stlReloadTick,
    is3Plus2,
    indexedPlanes,
  ]);

  // Render 3D Deviation Heatmap overlay when active
  useEffect(() => {
    const hmGroup = heatmapGroupRef.current;
    if (!hmGroup) return;
    disposeObjectTree(hmGroup);
    hmGroup.clear();

    if (!showHeatmap || !heatmapData || !heatmapData.vertices?.length) return;

    const verts = heatmapData.vertices;
    const devs = heatmapData.deviations_mm || [];
    const tol = Math.max(0.005, heatmapData.tolerance_limit_mm ?? 0.05);
    const n = Math.min(verts.length, devs.length || verts.length);

    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);
    const tmpColor = new THREE.Color();

    for (let i = 0; i < n; i++) {
      const v = verts[i];
      const pIdx = i * 3;
      positions[pIdx] = Number(v[0]) || 0;
      positions[pIdx + 1] = Number(v[1]) || 0;
      positions[pIdx + 2] = Number(v[2]) || 0;

      const d = Number(devs[i] ?? 0);
      if (d > tol) {
        const t = Math.min(1, (d - tol) / (tol * 6));
        tmpColor.copy(COLOR_HM_EXCESS).lerp(COLOR_HM_EXCESS_DEEP, t);
      } else if (d < -tol) {
        const t = Math.min(1, (-d - tol) / (tol * 4));
        tmpColor.copy(COLOR_HM_GOUGE).lerp(COLOR_HM_GOUGE_DEEP, t);
      } else {
        tmpColor.copy(COLOR_HM_INTOL);
      }

      colors[pIdx] = tmpColor.r;
      colors[pIdx + 1] = tmpColor.g;
      colors[pIdx + 2] = tmpColor.b;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const bbox = getBodyBBox(selectedBody);
    const maxDim = Math.max(bbox.dx, bbox.dy, bbox.dz, 20);
    const pointSize = Math.max(1.4, Math.min(4.2, maxDim * 0.032));

    const mat = new THREE.PointsMaterial({
      size: pointSize,
      vertexColors: true,
      map: pointTexRef.current || undefined,
      alphaTest: 0.25,
      transparent: true,
      opacity: 0.94,
      sizeAttenuation: true,
      depthWrite: false,
    });

    hmGroup.add(new THREE.Points(geo, mat));
  }, [showHeatmap, heatmapData, selectedBody]);

  useEffect(() => {
    if (selectedBody) {
      applyCameraPreset('Iso');
    }
  }, [manifest?.job_id, selectedBodyIndex]);

  useEffect(() => {
    const tpGroup = toolpathGroupRef.current;
    if (!tpGroup) return;
    disposeObjectTree(tpGroup);
    tpGroup.clear();
    activeTrailRef.current = null;

    if (moves.length === 0) return;

    const positions = new Float32Array(moves.length * 6);
    const colors = new Float32Array(moves.length * 6);

    for (let i = 0; i < moves.length; i++) {
      const m = moves[i];
      const pIdx = i * 6;
      positions[pIdx] = m.x0;
      positions[pIdx + 1] = m.y0;
      positions[pIdx + 2] = m.z0;
      positions[pIdx + 3] = m.x1;
      positions[pIdx + 4] = m.y1;
      positions[pIdx + 5] = m.z1;

      const c = m.kind === 'rapid' ? COLOR_Rapid : m.kind === 'plunge' ? COLOR_Plunge : COLOR_Feed;
      colors[pIdx] = c.r;
      colors[pIdx + 1] = c.g;
      colors[pIdx + 2] = c.b;
      colors[pIdx + 3] = c.r;
      colors[pIdx + 4] = c.g;
      colors[pIdx + 5] = c.b;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const mat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.82,
    });
    tpGroup.add(new THREE.LineSegments(geo, mat));

    const trailGeo = new THREE.BufferGeometry();
    trailGeo.setAttribute('position', new THREE.BufferAttribute(positions.slice(), 3));
    const trailMat = new THREE.LineBasicMaterial({
      color: '#0E6BA8',
      transparent: true,
      opacity: 0.98,
    });
    const trailLines = new THREE.LineSegments(trailGeo, trailMat);
    trailGeo.setDrawRange(0, 2);
    tpGroup.add(trailLines);
    activeTrailRef.current = trailLines;
  }, [moves]);

  useEffect(() => {
    if (partGroupRef.current) partGroupRef.current.visible = showPart;
    if (stockGroupRef.current) stockGroupRef.current.visible = showStock;
    if (keepoutGroupRef.current) keepoutGroupRef.current.visible = showKeepout;
    if (trunnionGroupRef.current) trunnionGroupRef.current.visible = showTrunnion && is3Plus2;
    if (twpGridGroupRef.current) twpGridGroupRef.current.visible = showTrunnion && is3Plus2;
    if (toolpathGroupRef.current) toolpathGroupRef.current.visible = showToolpath;
    if (heatmapGroupRef.current) heatmapGroupRef.current.visible = showHeatmap;
  }, [showPart, showStock, showKeepout, showTrunnion, is3Plus2, showToolpath, showHeatmap]);

  useEffect(() => {
    const cutter = cutterGroupRef.current;
    const trail = activeTrailRef.current;
    if (!cutter) return;

    if (!activeMove || !showToolpath) {
      cutter.visible = false;
      if (trail) trail.geometry.setDrawRange(0, 0);
      return;
    }

    cutter.visible = true;
    cutter.position.set(activeMove.x1, activeMove.y1, activeMove.z1);
    const bDeg = activeMove.bDeg ?? 0;
    const cDeg = activeMove.cDeg ?? 0;
    const qZ = new THREE.Quaternion().setFromAxisAngle(
      new THREE.Vector3(0, 0, 1),
      (-cDeg * Math.PI) / 180
    );
    const qY = new THREE.Quaternion().setFromAxisAngle(
      new THREE.Vector3(0, 1, 0),
      (bDeg * Math.PI) / 180
    );
    cutter.quaternion.multiplyQuaternions(qZ, qY);
    const scaleRadius = Math.max(0.4, (activeMove.toolDiameterMm || 6) / 6.0);
    cutter.scale.set(scaleRadius, scaleRadius, 1);

    if (trail) {
      trail.geometry.setDrawRange(0, (clampedMoveIndex + 1) * 2);
    }
  }, [activeMove, clampedMoveIndex, showToolpath]);

  useEffect(() => {
    if (!isPlaying || moves.length === 0) return;
    let lastTime = performance.now();
    let accum = clampedMoveIndex;
    let raf = 0;

    const movesPerSec = speed === 20 ? 120 : speed === 5 ? 32 : 7;

    const step = (now: number) => {
      const dt = (now - lastTime) / 1000;
      lastTime = now;
      accum += dt * movesPerSec;
      const nextIdx = Math.floor(accum);
      if (nextIdx >= moves.length - 1) {
        onMoveIndexChange(moves.length - 1);
        setIsPlaying(false);
        return;
      }
      onMoveIndexChange(nextIdx);
      raf = requestAnimationFrame(step);
    };

    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying, speed, moves.length]);

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const files = Array.from(e.dataTransfer.files || []);
    if (files.length > 0) {
      onDropFiles(files);
    }
  };

  const presets: CameraPreset[] = ['Iso', 'Top', 'Front', 'Right', 'Fit'];
  const heatmapTol = heatmapData?.tolerance_limit_mm ?? 0.05;

  return (
    <section className="viewport-container" data-testid="viewport-3d">
      {manifest && (
        <>
          <div className="viewport-toolbar">
            <div className="segmented-group" role="group" aria-label="Viewport layers">
              <button
                type="button"
                className={`seg-btn ${showPart ? 'is-active' : ''}`}
                onClick={() => setShowPart((v) => !v)}
                data-testid="toggle-part"
              >
                <span className="seg-dot" />
                Part
              </button>
              <button
                type="button"
                className={`seg-btn ${showStock ? 'is-active' : ''}`}
                onClick={() => setShowStock((v) => !v)}
                data-testid="toggle-stock"
              >
                <span className="seg-dot" />
                Stock
              </button>
              <button
                type="button"
                className={`seg-btn ${showKeepout ? 'is-active' : ''}`}
                onClick={() => setShowKeepout((v) => !v)}
                data-testid="toggle-keepout"
              >
                <span className="seg-dot" />
                Fixtures
              </button>
              {is3Plus2 && (
                <button
                  type="button"
                  className={`seg-btn ${showTrunnion ? 'is-active' : ''}`}
                  onClick={() => setShowTrunnion((v) => !v)}
                  data-testid="toggle-trunnion"
                >
                  <span className="seg-dot" />
                  Trunnion
                </button>
              )}
              <button
                type="button"
                className={`seg-btn ${showToolpath ? 'is-active' : ''}`}
                onClick={() => setShowToolpath((v) => !v)}
                data-testid="toggle-toolpath"
              >
                <span className="seg-dot" />
                Toolpath
              </button>
              <button
                type="button"
                className={`seg-btn ${showHeatmap && heatmapPath ? 'is-active' : ''}`}
                onClick={onToggleHeatmap}
                disabled={!heatmapPath}
                data-testid="toggle-heatmap"
                title={
                  heatmapPath
                    ? 'Toggle 3D surface deviation map'
                    : 'No 3D deviation map available for this part'
                }
              >
                <span
                  className="seg-dot"
                  style={showHeatmap && heatmapPath ? { background: 'var(--ok)' } : undefined}
                />
                {heatmapLoading ? 'Loading map...' : 'Deviation map'}
              </button>
              {manifest.assembly.body_count > 1 && (
                <button
                  type="button"
                  className={`seg-btn ${showAllBodies ? 'is-active' : ''}`}
                  onClick={() => setShowAllBodies((v) => !v)}
                >
                  <span className="seg-dot" />
                  {showAllBodies ? 'All parts' : 'Selected only'}
                </button>
              )}
            </div>

            <div className="segmented-group" role="group" aria-label="Camera views">
              {presets.map((preset) => (
                <button
                  key={preset}
                  type="button"
                  className="seg-btn"
                  onClick={() => applyCameraPreset(preset)}
                  data-testid={`cam-preset-${preset.toLowerCase()}`}
                >
                  {preset}
                </button>
              ))}
            </div>
          </div>

          {/* Multi-Setup Switcher Bar */}
          {setupPills.length > 0 && (
            <div className="setup-switcher-bar" data-testid="setup-switcher-bar">
              <span className="topbar-field-label">Setup</span>
              <div className="segmented-group" role="group" aria-label="CAM Setup Switcher">
                {setupPills.length > 1 && (
                  <button
                    type="button"
                    className={`seg-btn ${selectedSetup === 'ALL' ? 'is-active' : ''}`}
                    onClick={() => {
                      setIsPlaying(false);
                      onSelectSetup('ALL');
                    }}
                    data-testid="setup-pill-ALL"
                  >
                    All ({setupPills.length})
                  </button>
                )}
                {setupPills.map((sp) => (
                  <button
                    key={sp.setupId}
                    type="button"
                    className={`seg-btn ${
                      selectedSetup === sp.setupId ||
                      (setupPills.length === 1 && selectedSetup === 'ALL')
                        ? 'is-active'
                        : ''
                    }`}
                    onClick={() => {
                      setIsPlaying(false);
                      onSelectSetup(sp.setupId);
                    }}
                    data-testid={`setup-pill-${sp.setupId}`}
                    title={`${sp.setupId}, WCS ${sp.wcs}, Axis ${sp.axis}${sp.jaw ? `, ${sp.jaw}` : ''}`}
                  >
                    <span className="mono">{sp.setupId}</span>
                    <span className="setup-wcs-tag mono">{sp.wcs}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </>
      )}

      <div
        className={`viewport-canvas-wrap ${manifest ? '' : 'is-launch-canvas'}`}
        ref={mountRef}
        onDragOver={(e) => {
          e.preventDefault();
          if (!isDragOver) setIsDragOver(true);
        }}
        onDragLeave={() => setIsDragOver(false)}
        onDrop={handleDrop}
      >
        {manifest && activeMove && (
          <div className="hud-overlay-top-left" data-testid="toolpath-hud">
            <div className="hud-box">
              <div className="row-between" style={{ gap: 14 }}>
                <strong style={{ color: 'var(--ink)' }}>Live tool position</strong>
                <span
                  className={`status-text ${
                    activeMove.kind === 'rapid'
                      ? 'status-crimson'
                      : activeMove.kind === 'plunge'
                        ? 'status-amber'
                        : 'status-emerald'
                  }`}
                >
                  <span
                    className={`status-dot ${
                      activeMove.kind === 'rapid'
                        ? 'dot-crimson'
                        : activeMove.kind === 'plunge'
                          ? 'dot-amber'
                          : 'dot-emerald'
                    }`}
                  />
                  {activeMove.kind === 'rapid'
                    ? 'Moving fast'
                    : activeMove.kind === 'plunge'
                      ? 'Plunging'
                      : 'Cutting'}{' '}
                  <span className="mono" style={{ color: 'var(--ink-3)', fontWeight: 500 }}>
                    {activeMove.cmd}
                  </span>
                </span>
              </div>
              <div className="hud-readout-grid">
                <span>X {fmtNum(activeMove.x1, 3)}</span>
                <span>Y {fmtNum(activeMove.y1, 3)}</span>
                <span>Z {fmtNum(activeMove.z1, 3)}</span>
                <span>N{activeMove.lineNo}</span>
                <span>F {activeMove.feed > 0 ? Math.round(activeMove.feed) : 'Rapid'}</span>
                <span>{activeMove.toolId}</span>
                <span>MRR {activeMove.mrr !== null ? fmtNum(activeMove.mrr, 2) : '—'}</span>
                <span>
                  Pwr {activeMove.powerKw !== null ? `${fmtNum(activeMove.powerKw, 2)} kW` : '—'}
                </span>
                <span>
                  {activeMove.planeId
                    ? `${activeMove.planeId} (B${fmtNum(activeMove.bDeg ?? 0, 1)}° C${fmtNum(activeMove.cDeg ?? 0, 1)}°)`
                    : activeMove.setupName}
                </span>
              </div>
            </div>
          </div>
        )}

        {manifest && !activeMove && isCots && (
          <div className="hud-overlay-top-left">
            <div
              className="hud-box"
              style={{
                borderLeft: '3px solid var(--cots)',
                maxWidth: 400,
              }}
            >
              <div className="row-between" style={{ marginBottom: 4 }}>
                <span className="status-text status-teal">
                  <span className="status-dot dot-teal" />
                  Standard purchased part
                </span>
                <span className="status-pill is-cots">Buy COTS</span>
              </div>
              <div style={{ color: 'var(--ink-2)', fontSize: 'var(--fs-13)', lineHeight: 1.45 }}>
                {formatCotsCategory(
                  selectedDecision?.part_category || selectedDecision?.drex_decision?.part_category
                ).replace(/^COTS[:\s]+/i, '')}{' '}
                is a standard catalog item. No CNC toolpath is needed; see Purchased hardware in Quote &amp; Files.
              </div>
            </div>
          </div>
        )}

        {manifest && !activeMove && dfmRejection && (
          <div className="hud-overlay-top-left">
            <div
              className="hud-box"
              style={{
                borderLeft: '3px solid var(--bad)',
                maxWidth: 420,
              }}
            >
              <div className="row-between" style={{ marginBottom: 4 }}>
                <span className="status-text status-crimson">
                  <span className="status-dot dot-crimson" />
                  No 3-axis toolpath generated
                </span>
                <span className="status-pill is-bad">Redesign needed</span>
              </div>
              <div style={{ color: 'var(--ink-2)', fontSize: 'var(--fs-13)', lineHeight: 1.45 }}>
                {(
                  dfmRejection.reasons?.[0] ||
                  'Part violates 3-axis machining constraints and requires 5-axis or EDM'
                ).replace(/\.$/, '')}. Check Redesign savings in the Overview tab.
              </div>
            </div>
          </div>
        )}

        {manifest && (
          <div className="hud-bottom-left-stack">
            {showHeatmap && heatmapData && (
              <div className="hud-heatmap-legend" data-testid="heatmap-legend">
                <strong style={{ color: 'var(--ink)' }}>
                  Surface deviation (±{fmtNum(heatmapTol, 3)} mm)
                </strong>
                <div className="legend-row">
                  <span className="legend-dot" style={{ background: 'var(--hm-excess)' }} />
                  <span>Excess &gt;+{fmtNum(heatmapTol, 2)}</span>
                </div>
                <div className="legend-row">
                  <span className="legend-dot" style={{ background: 'var(--hm-intol)' }} />
                  <span>In tolerance</span>
                </div>
                <div className="legend-row">
                  <span className="legend-dot" style={{ background: 'var(--hm-gouge)' }} />
                  <span>Gouge &lt;-{fmtNum(heatmapTol, 2)}</span>
                </div>
                <span style={{ color: 'var(--ink-3)' }}>
                  {heatmapData.vertices.length.toLocaleString()} pts
                </span>
              </div>
            )}

            <div className="hud-legend-strip">
              <div className="legend-row">
                <span className="legend-swatch" style={{ background: 'var(--tp-rapid)' }} />
                <span>Rapid (G00)</span>
              </div>
              <div className="legend-row">
                <span className="legend-swatch" style={{ background: 'var(--tp-feed)' }} />
                <span>Cutting (G01/02/03)</span>
              </div>
              <div className="legend-row">
                <span className="legend-swatch" style={{ background: 'var(--tp-plunge)' }} />
                <span>Plunge / drill</span>
              </div>
              <div className="legend-row">
                <span className="legend-swatch" style={{ background: 'var(--tp-trail)' }} />
                <span>Current trail</span>
              </div>
            </div>
          </div>
        )}

        <svg
          width="64"
          height="64"
          viewBox="-33 -33 66 66"
          aria-label="Coordinate axes"
          style={{
            position: 'absolute',
            bottom: 12,
            right: 12,
            pointerEvents: 'none',
            background: 'rgba(255, 255, 255, 0.92)',
            border: '1px solid var(--border)',
            borderRadius: 6,
          }}
        >
          <line x1="0" y1="0" x2={trihedronAxes.x[0]} y2={trihedronAxes.x[1]} stroke="#D93829" strokeWidth="1.8" />
          <text x={trihedronAxes.x[0] * 1.28} y={trihedronAxes.x[1] * 1.28 + 3} textAnchor="middle" fill="#D93829" fontSize="9" fontFamily="var(--font-mono)" fontWeight="600">X</text>
          <line x1="0" y1="0" x2={trihedronAxes.y[0]} y2={trihedronAxes.y[1]} stroke="#137A4B" strokeWidth="1.8" />
          <text x={trihedronAxes.y[0] * 1.28} y={trihedronAxes.y[1] * 1.28 + 3} textAnchor="middle" fill="#137A4B" fontSize="9" fontFamily="var(--font-mono)" fontWeight="600">Y</text>
          <line x1="0" y1="0" x2={trihedronAxes.z[0]} y2={trihedronAxes.z[1]} stroke="#0E6BA8" strokeWidth="1.8" />
          <text x={trihedronAxes.z[0] * 1.28} y={trihedronAxes.z[1] * 1.28 + 3} textAnchor="middle" fill="#0E6BA8" fontSize="9" fontFamily="var(--font-mono)" fontWeight="600">Z</text>
        </svg>

        {!manifest && (
          <div className="hud-launch">
            <div className="launch-sheet">
              {isCompiling ? (
                <div style={{ padding: '16px 0' }}>
                  <div className="row-between" style={{ marginBottom: 10 }}>
                    <h1 className="launch-title" style={{ margin: 0, fontSize: 'var(--fs-22)' }}>
                      Compiling assembly...
                    </h1>
                    <span style={{ fontWeight: 700, color: 'var(--brand)', fontSize: 'var(--fs-16)' }}>
                      {compileElapsedSec.toFixed(1)} s
                    </span>
                  </div>
                  <p className="launch-subtitle" style={{ marginBottom: 14 }}>
                    Analyzing 3D geometry, selecting processes, generating toolpaths, and verifying
                    for collisions.
                  </p>
                  <div className="compile-progress-line">
                    <div className="compile-progress-bar" />
                  </div>
                </div>
              ) : (
                <div className="launch-grid">
                  <div>
                    <h1 className="launch-title">
                      Turn CAD assemblies into verified CNC programs and instant quotes
                    </h1>
                    <p className="launch-subtitle">
                      Upload a STEP model with your RFQ email or 2D drawings. Zero-CAM routes every
                      part, verifies toolpaths in 3D, and prices the job.
                    </p>

                    <div className="launch-steps">
                      <div className="launch-step">
                        <span className="launch-step-num">1</span>
                        <span className="launch-step-text">Add STEP, drawings, or email</span>
                      </div>
                      <div className="launch-step">
                        <span className="launch-step-num">2</span>
                        <span className="launch-step-text">Route parts &amp; verify 3D cuts</span>
                      </div>
                      <div className="launch-step">
                        <span className="launch-step-num">3</span>
                        <span className="launch-step-text">Download G-code &amp; quote</span>
                      </div>
                    </div>

                    <div className={`dropzone-box ${isDragOver ? 'is-drag-over' : ''}`}>
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 600, color: 'var(--ink)' }}>
                          Drop STEP files, RFQ email, or 2D drawings here
                        </div>
                        <div style={{ color: 'var(--ink-2)', fontSize: 'var(--fs-12)', marginTop: 3 }}>
                          Supports .step, .stp, .txt, .png, and .pdf files
                        </div>
                      </div>
                      <input
                        ref={dropInputRef}
                        type="file"
                        multiple
                        accept=".step,.stp,.txt,.md,.png,.jpg,.jpeg,.pdf"
                        style={{ display: 'none' }}
                        onChange={(e) => {
                          const files = Array.from(e.target.files || []);
                          if (files.length > 0) onDropFiles(files);
                          e.target.value = '';
                        }}
                      />
                      <button
                        type="button"
                        className="cad-btn cad-btn-primary"
                        onClick={() => dropInputRef.current?.click()}
                      >
                        Choose files
                      </button>
                    </div>
                  </div>

                  <div>
                    <div className="launch-section-label">Try a sample project</div>
                    {fixtures.length > 0 ? (
                      <div className="fixture-list">
                        {fixtures.slice(0, 5).map((fx) => {
                          const meta = FIXTURE_LABELS[fx.id];
                          return (
                            <button
                              key={fx.id}
                              type="button"
                              className="fixture-row"
                              onClick={() => onQuickCompileFixture(fx.id)}
                              data-testid={`quick-compile-${fx.id}`}
                            >
                              <div className="fixture-row-info">
                                <div className="fixture-row-title">{meta?.title || fx.name}</div>
                                <div className="fixture-row-sub">
                                  {meta?.subtitle || `${fx.files?.length ?? 0} files`}
                                </div>
                              </div>
                              <span className="fixture-row-action">Open &amp; compile</span>
                            </button>
                          );
                        })}
                      </div>
                    ) : (
                      <div className="empty-state">
                        Sample projects will appear once the backend engine connects.
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {manifest && (
        <div className="scrubber-bar" data-testid="toolpath-scrubber">
          <div className="segmented-group">
            <button
              type="button"
              className={`seg-btn ${isPlaying ? 'is-active' : ''}`}
              disabled={moves.length === 0}
              onClick={() => {
                if (clampedMoveIndex >= moves.length - 1) onMoveIndexChange(0);
                setIsPlaying((p) => !p);
              }}
              data-testid="play-pause-btn"
              title="Play or pause toolpath animation (Space)"
            >
              {isPlaying ? 'Pause' : 'Play'}
            </button>

            <button
              type="button"
              className="seg-btn"
              disabled={moves.length === 0 || clampedMoveIndex <= 0}
              onClick={() => {
                setIsPlaying(false);
                onMoveIndexChange(Math.max(0, clampedMoveIndex - 1));
              }}
              title="Previous move (Left Arrow)"
              aria-label="Previous move"
            >
              &lt;
            </button>

            <button
              type="button"
              className="seg-btn"
              disabled={moves.length === 0 || clampedMoveIndex >= moves.length - 1}
              onClick={() => {
                setIsPlaying(false);
                onMoveIndexChange(Math.min(moves.length - 1, clampedMoveIndex + 1));
              }}
              title="Next move (Right Arrow)"
              aria-label="Next move"
            >
              &gt;
            </button>
          </div>

          <input
            type="range"
            className="scrubber-slider"
            min={0}
            max={Math.max(0, moves.length - 1)}
            value={clampedMoveIndex}
            disabled={moves.length === 0}
            onChange={(e) => {
              setIsPlaying(false);
              onMoveIndexChange(Number(e.target.value));
            }}
            data-testid="scrubber-slider"
          />

          <div className="segmented-group" role="group" aria-label="Playback speed">
            {([1, 5, 20] as PlaybackSpeed[]).map((spd) => (
              <button
                key={spd}
                type="button"
                className={`seg-btn ${speed === spd ? 'is-active' : ''}`}
                onClick={() => setSpeed(spd)}
                data-testid={`speed-${spd}x`}
              >
                {spd}x
              </button>
            ))}
          </div>

          <span className="scrubber-counter">
            {moves.length > 0 ? `Step ${clampedMoveIndex + 1} of ${moves.length.toLocaleString()}` : 'Step 0 of 0'}
          </span>
        </div>
      )}
    </section>
  );
};
