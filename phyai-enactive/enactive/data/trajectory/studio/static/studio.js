import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const SERIES_COLORS = [
  "#63c6b5", "#f1a35e", "#79aef2", "#e887aa", "#e3c65d", "#7fc879",
  "#c394e8", "#e07162", "#78c6dc", "#b7b75a", "#d695c5", "#9cb2c9",
];

const TASK_LABELS = {
  navigation: "导航",
  manipulation: "操作",
  whole_body: "全身控制",
  mixed: "多形态",
};

const ROLE_LABELS = {
  base: "机体",
  planned: "规划",
  center: "中心",
  root: "根节点",
  eef: "末端",
  left_eef: "左末端",
  right_eef: "右末端",
  left_hand: "左手",
  right_hand: "右手",
  left_foot: "左足",
  right_foot: "右足",
  object: "物体",
  other: "空间点",
};

const TRACK_SOURCE_LABELS = { state: "状态", action: "动作" };
const TRACK_CATEGORY_LABELS = {
  eef: "末端 / 夹爪中心",
  left_eef: "左臂末端",
  right_eef: "右臂末端",
  left_foot: "左足端",
  right_foot: "右足端",
  gripper: "夹爪",
  center: "中心位置",
  planned: "任务路径",
  object: "物体",
  other: "其他位置",
};
const TRACK_CATEGORY_COLORS = {
  eef: "#63c6b5",
  left_eef: "#79aef2",
  right_eef: "#e887aa",
  left_foot: "#7fc879",
  right_foot: "#f1a35e",
  gripper: "#f1a35e",
  center: "#c394e8",
  planned: "#e3c65d",
  object: "#e07162",
  other: "#9cb2c9",
};
const TRACK_CATEGORY_ORDER = [
  "center", "eef", "left_eef", "right_eef", "left_foot", "right_foot", "gripper", "planned", "object", "other",
];
const UNATTACHED_CAMERA_COLOR = "#aeb9b4";

const $ = (selector) => document.querySelector(selector);
const elements = {
  root: $("#trajectory-studio"),
  source: $("#source-select"),
  episode: $("#episode-select"),
  sourceKind: $("#source-kind"),
  connection: $("#connection-status"),
  episodeLabel: $("#episode-label"),
  instruction: $("#instruction"),
  factFrames: $("#fact-frames"),
  factFps: $("#fact-fps"),
  factRobot: $("#fact-robot"),
  trackCount: $("#track-count"),
  trackSourceToggles: $("#track-source-toggles"),
  trackCategoryToggles: $("#track-category-toggles"),
  cameraCount: $("#camera-count"),
  cameraToggles: $("#camera-toggles"),
  cameraPanel: $("#camera-panel"),
  cameraPanelTitle: $("#camera-panel-title"),
  cameraGrid: $("#camera-grid"),
  cameraFrameLabel: $("#camera-frame-label"),
  world: $("#world-3d"),
  webglError: $("#webgl-error"),
  sceneCoordinate: $("#scene-coordinate"),
  axisX: $("#axis-x-label"),
  axisY: $("#axis-y-label"),
  axisZ: $("#axis-z-label"),
  sceneGripperState: $("#scene-gripper-state"),
  fitScene: $("#fit-scene"),
  previous: $("#previous-frame"),
  play: $("#play-button"),
  next: $("#next-frame"),
  slider: $("#frame-slider"),
  frameLabel: $("#frame-label"),
  timeLabel: $("#time-label"),
  speed: $("#speed-select"),
  planeSelect: $("#plane-select"),
  planeLabel: $("#plane-label"),
  planeGrid: $("#plane-grid"),
  signalBand: $("#signal-band"),
  signalCount: $("#signal-count"),
  signalGrid: $("#signal-grid"),
  formatButton: $("#format-button"),
  formatDialog: $("#format-dialog"),
  closeFormat: $("#close-format"),
  formatCameraSummary: $("#format-camera-summary"),
  formatTrackSummary: $("#format-track-summary"),
  formatSignalSummary: $("#format-signal-summary"),
  formatTable: $("#format-table-body"),
  exportLink: $("#export-link"),
  theme: $("#theme-button"),
  undo: $("#undo-button"),
  redo: $("#redo-button"),
  saveAnnotation: $("#save-annotation-button"),
  annotationStudio: $("#annotation-studio"),
  annotationSaveStatus: $("#annotation-save-status"),
  annotationExport: $("#annotation-export-link"),
  materialize: $("#materialize-button"),
  annotationTask: $("#annotation-task"),
  cropRangeLabel: $("#crop-range-label"),
  cropIn: $("#crop-in-button"),
  cropOut: $("#crop-out-button"),
  cropReset: $("#crop-reset-button"),
  subtaskForm: $("#subtask-form"),
  subtaskInput: $("#subtask-input"),
  subtaskList: $("#subtask-list"),
  annotationRuler: $("#annotation-ruler"),
  cropWindow: $("#crop-window"),
  annotationPlayhead: $("#annotation-playhead"),
  rulerTicks: $("#ruler-ticks"),
  annotationTracks: $("#annotation-tracks"),
  addSegment: $("#add-segment-button"),
  deleteSegment: $("#delete-segment-button"),
  selectedSegmentLabel: $("#selected-segment-label"),
  outcomeEditor: $("#outcome-editor"),
  failureModeRow: $("#failure-mode-row"),
  outcomePredicate: $("#outcome-predicate"),
  outcomeLesson: $("#outcome-lesson"),
  goalMetElsewhereLabel: $("#goal-met-elsewhere-label"),
  goalMetElsewhere: $("#goal-met-elsewhere"),
  noteForm: $("#note-form"),
  noteInput: $("#note-input"),
  noteList: $("#note-list"),
  noteCount: $("#note-count"),
  bboxLabel: $("#bbox-label-input"),
  bboxDraw: $("#bbox-draw-button"),
  bboxList: $("#bbox-list"),
  boxCount: $("#box-count"),
  loading: $("#loading-layer"),
  toast: $("#toast"),
};

const state = {
  catalog: [],
  episodes: [],
  episode: null,
  sourceId: "",
  episodeIndex: 0,
  frame: 0,
  speed: 1,
  originMode: "support",
  plane: "xy",
  playing: false,
  lastTick: 0,
  frameCarry: 0,
  nativeBuffering: false,
  playbackGeneration: 0,
  visibleTrackSources: new Set(),
  visibleTrackCategories: new Set(),
  visibleCameras: new Set(),
  editable: false,
  materializable: false,
  annotation: null,
  selectedSubtaskId: "",
  selectedSegmentId: "",
  annotationHistory: [],
  annotationFuture: [],
  annotationLocalVersion: 0,
  annotationDirty: false,
  annotationSaving: false,
  annotationSavePending: false,
  annotationSaveBlocked: false,
  annotationSaveTimer: null,
  bboxDrawing: false,
  theme: localStorage.getItem("trajectory-studio-theme") || "system",
};

class WorldScene {
  constructor(container) {
    this.container = container;
    this.trackObjects = new Map();
    this.cameraObjects = new Map();
    this.dataGroup = new THREE.Group();
    try {
      this.renderer = new THREE.WebGLRenderer({
        antialias: true,
        powerPreference: "high-performance",
        preserveDrawingBuffer: true,
      });
    } catch (error) {
      elements.webglError.hidden = false;
      throw error;
    }
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.id = "trajectory-canvas";
    this.renderer.domElement.setAttribute("aria-label", "可旋转缩放的三维轨迹场景");
    container.prepend(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(44, 1, 0.005, 2000);
    this.camera.up.set(0, 1, 0);
    this.camera.position.set(4.8, 4.1, 5.6);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.screenSpacePanning = true;
    this.controls.target.set(0, 0.3, 0);
    this.controls.minDistance = 0.05;
    this.controls.maxDistance = 500;

    this.scene.add(this.dataGroup);
    this.grid = new THREE.GridHelper(10, 20, 0x66847f, 0x32423f);
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.34;
    this.scene.add(this.grid);
    this.axes = createFluAxes(0.75);
    this.scene.add(this.axes);
    this.scene.add(new THREE.HemisphereLight(0xd9f4ee, 0x1a2223, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 1.8);
    key.position.set(3, 6, 4);
    this.scene.add(key);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();
    this.applyTheme();
  }

  clear() {
    for (const object of this.trackObjects.values()) {
      this.dataGroup.remove(object.group);
      disposeObject(object.group);
    }
    this.trackObjects.clear();
    for (const object of this.cameraObjects.values()) {
      this.dataGroup.remove(object.group);
      disposeObject(object.group);
    }
    this.cameraObjects.clear();
  }

  load(episode) {
    this.clear();
    episode.trajectories.forEach((track, index) => {
      const color = TRACK_CATEGORY_COLORS[track.category] || SERIES_COLORS[index % SERIES_COLORS.length];
      const group = new THREE.Group();
      const faintGeometry = new THREE.BufferGeometry();
      const progressGeometry = new THREE.BufferGeometry();
      const faintMaterial = createTrajectoryLineMaterial(track, color, 0.42);
      const faintLine = new THREE.Line(
        faintGeometry,
        faintMaterial,
      );
      const progressMaterial = createTrajectoryLineMaterial(track, color, 0.98);
      const progressLine = new THREE.Line(
        progressGeometry,
        progressMaterial,
      );
      const marker = createTrackMarker(track, color);
      const arrow = new THREE.ArrowHelper(
        new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.028, color, 0.008, 0.004,
      );
      arrow.visible = Boolean(track.directions?.length) && track.category !== "gripper";
      group.add(faintLine, progressLine, marker, arrow);
      const gripperEnvelope = createGripperEnvelope(track, color);
      if (gripperEnvelope) group.add(...gripperEnvelope.objects);
      const articulation = createArticulation(track, color);
      if (articulation) group.add(...articulation.objects);
      this.dataGroup.add(group);
      this.trackObjects.set(track.id, {
        track, group, faintGeometry, progressGeometry, marker, arrow, gripperEnvelope, articulation, points: [], color,
      });
    });
    episode.cameras.filter(cameraHasPosition).forEach((camera) => {
      const color = cameraVisualColor(camera, episode);
      const hasOrientation = cameraHasOrientation(camera);
      const hasFrustum = cameraHasFrustum(camera);
      const group = new THREE.Group();
      group.userData.attachmentRole = camera.attachment_role || "";
      group.userData.color = color;
      const body = new THREE.Mesh(
        hasOrientation
          ? new THREE.ConeGeometry(0.012, 0.025, 4)
          : new THREE.SphereGeometry(0.0045, 12, 8),
        new THREE.MeshBasicMaterial({ color, wireframe: true }),
      );
      const forward = new THREE.ArrowHelper(
        new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 0.05, color, 0.012, 0.006,
      );
      const frustumGeometry = new THREE.BufferGeometry();
      const frustum = new THREE.LineSegments(
        frustumGeometry,
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.82 }),
      );
      group.add(body);
      if (hasOrientation) group.add(forward);
      if (hasFrustum) group.add(frustum);
      this.dataGroup.add(group);
      this.cameraObjects.set(camera.id, {
        camera, group, body, forward, frustumGeometry, frustum,
        points: [], hasOrientation, hasFrustum,
      });
    });
    this.rebuildCoordinates(false);
  }

  rebuildCoordinates(fit = true) {
    if (!state.episode) return;
    for (const object of this.trackObjects.values()) {
      object.points = trackCoordinates(object.track).map(worldPoint);
      object.faintGeometry.setFromPoints(object.points);
      object.progressGeometry.setFromPoints(object.points);
      rebuildGripperEnvelope(object);
      rebuildArticulation(object);
      object.group.children
        .filter((child) => child.isLine && child.geometry.getAttribute("position")?.count)
        .forEach((line) => line.computeLineDistances());
      object.progressGeometry.setDrawRange(0, 1);
      object.group.visible = trackIsVisible(object.track);
    }
    for (const object of this.cameraObjects.values()) {
      object.points = cameraPositions(object.camera).map(worldPoint);
      object.group.visible = cameraIsVisible(object.camera);
    }
    this.scaleSceneHelpers();
    this.updateFrame(state.frame);
    if (fit) this.fit();
  }

  scaleSceneHelpers() {
    const box = new THREE.Box3();
    for (const object of this.trackObjects.values()) {
      object.points.forEach((point) => box.expandByPoint(point));
    }
    for (const object of this.cameraObjects.values()) {
      const point = object.points[sampleIndex(object.camera.calibration, state.frame)];
      if (point) box.expandByPoint(point);
    }
    const size = box.isEmpty() ? 1 : Math.max(...box.getSize(new THREE.Vector3()).toArray(), 0.2);
    const helperScale = clamp(size, 0.75, 1.5);
    this.grid.scale.setScalar(Math.max(size / 8, 0.03));
    this.axes.scale.setScalar(clamp(size / 3, 0.18, 2));
    for (const object of this.trackObjects.values()) {
      object.marker.scale.setScalar(object.track.category === "gripper" ? 1 : helperScale);
      object.arrow.setLength(0.028 * helperScale, 0.008 * helperScale, 0.004 * helperScale);
    }
    this.cameraVisualScale = clamp(size * 0.18, 0.08, 0.4);
    for (const object of this.cameraObjects.values()) {
      object.body.scale.setScalar(helperScale);
    }
  }

  updateFrame(frame) {
    for (const object of this.trackObjects.values()) {
      const sample = sampleIndex(object.track, frame);
      const point = object.points[sample] || new THREE.Vector3();
      object.progressGeometry.setDrawRange(0, Math.max(1, sample + 1));
      object.marker.position.copy(point);
      updateGripperEnvelope(object, sample);
      updateArticulation(object, sample);
      if (object.track.directions?.[sample]) {
        const direction = directionPoint(trackVectorCoordinates(object.track.directions[sample]));
        if (direction.lengthSq() > 1e-10) {
          direction.normalize();
          object.arrow.setDirection(direction);
        }
        object.arrow.position.copy(point);
      }
    }
    for (const object of this.cameraObjects.values()) {
      updateCameraObject(object, frame, this.cameraVisualScale || 0.1);
    }
  }

  setVisible(trackId, visible) {
    const object = this.trackObjects.get(trackId);
    if (object) object.group.visible = visible;
  }

  setCameraVisible(cameraId, visible) {
    const object = this.cameraObjects.get(cameraId);
    if (object) object.group.visible = visible && cameraAttachmentIsVisible(object.camera);
  }

  refreshCameraVisibility() {
    for (const object of this.cameraObjects.values()) {
      object.group.visible = cameraIsVisible(object.camera);
    }
  }

  fit() {
    const box = new THREE.Box3();
    for (const object of this.trackObjects.values()) {
      if (!object.group.visible) continue;
      object.points.forEach((point) => box.expandByPoint(point));
      object.articulation?.allPoints.forEach((point) => box.expandByPoint(point));
    }
    for (const object of this.cameraObjects.values()) {
      if (!object.group.visible) continue;
      const point = object.points[sampleIndex(object.camera.calibration, state.frame)];
      if (point) box.expandByPoint(point);
    }
    if (box.isEmpty()) return;
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const radius = Math.max(size.length() * 0.62, 0.14);
    const longestAxis = size.x >= size.y && size.x >= size.z
      ? "x" : size.y >= size.z ? "y" : "z";
    const direction = {
      x: new THREE.Vector3(0.35, 0.82, 1.2),
      y: new THREE.Vector3(1.2, 0.35, 0.82),
      z: new THREE.Vector3(1.2, 0.82, 0.35),
    }[longestAxis].normalize();
    this.camera.near = Math.max(radius / 500, 0.001);
    this.camera.far = Math.max(radius * 80, 20);
    this.camera.updateProjectionMatrix();
    this.camera.position.copy(center).addScaledVector(direction, radius * 2.25);
    this.controls.target.copy(center);
    this.controls.update();
  }

  applyTheme() {
    const dark = effectiveTheme() === "dark";
    this.renderer.setClearColor(dark ? 0x0b1010 : 0x151c1c, 1);
    this.grid.material.color.set(dark ? 0x47605c : 0x607b76);
  }

  resize() {
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

function createTrajectoryLineMaterial(track, color, opacity) {
  return track.line_style === "dashed"
    ? new THREE.LineDashedMaterial({
      color, transparent: true, opacity, dashSize: 0.012, gapSize: 0.008,
    })
    : new THREE.LineBasicMaterial({ color, transparent: true, opacity });
}

function createFluAxes(length) {
  const group = new THREE.Group();
  [
    [[length, 0, 0], 0xed756f],
    [[0, length, 0], 0x67c493],
    [[0, 0, length], 0x77a6ef],
  ].forEach(([endpoint, color]) => {
    const geometry = new THREE.BufferGeometry().setFromPoints([
      worldPoint([0, 0, 0]),
      worldPoint(endpoint),
    ]);
    group.add(new THREE.Line(geometry, new THREE.LineBasicMaterial({ color })));
  });
  return group;
}

function updateCameraObject(object, frame, depth) {
  const calibration = object.camera.calibration;
  const sample = sampleIndex(calibration, frame);
  const position = object.points[sample] || new THREE.Vector3();
  object.body.position.copy(position);
  if (!object.hasOrientation) return;
  const forward = directionPoint(cameraVectorCoordinates(calibration.forward_vectors[sample]));
  const rawUp = directionPoint(cameraVectorCoordinates(calibration.up_vectors[sample]));
  if (forward.lengthSq() < 1e-10 || rawUp.lengthSq() < 1e-10) return;
  forward.normalize();
  const up = rawUp.addScaledVector(forward, -rawUp.dot(forward)).normalize();
  const right = new THREE.Vector3().crossVectors(forward, up).normalize();
  object.body.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), forward);
  object.forward.position.copy(position);
  object.forward.setDirection(forward);
  object.forward.setLength(depth * 0.72, depth * 0.18, depth * 0.08);
  if (!object.hasFrustum) return;
  const horizontal = Math.tan(THREE.MathUtils.degToRad(calibration.horizontal_fov_deg) / 2) * depth;
  const vertical = Math.tan(THREE.MathUtils.degToRad(calibration.vertical_fov_deg) / 2) * depth;
  const center = position.clone().addScaledVector(forward, depth);
  const corners = [
    center.clone().addScaledVector(right, -horizontal).addScaledVector(up, vertical),
    center.clone().addScaledVector(right, horizontal).addScaledVector(up, vertical),
    center.clone().addScaledVector(right, horizontal).addScaledVector(up, -vertical),
    center.clone().addScaledVector(right, -horizontal).addScaledVector(up, -vertical),
  ];
  const segments = [];
  corners.forEach((corner, index) => {
    segments.push(position, corner, corner, corners[(index + 1) % corners.length]);
  });
  object.frustumGeometry.setFromPoints(segments);
}

function createGripperEnvelope(track, color) {
  if (!track.gripper_openings?.length || !track.gripper_axes?.length) return null;
  const crossbarGeometry = new THREE.BufferGeometry();
  const crossbar = new THREE.Line(
    crossbarGeometry,
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 1 }),
  );
  const endpointsGeometry = new THREE.BufferGeometry();
  const endpoints = new THREE.Points(
    endpointsGeometry,
    new THREE.PointsMaterial({ color, size: 6, sizeAttenuation: false }),
  );
  return {
    crossbarGeometry,
    endpointsGeometry,
    crossbar,
    endpoints,
    leftPoints: [],
    rightPoints: [],
    objects: [crossbar, endpoints],
  };
}

function rebuildGripperEnvelope(object) {
  const envelope = object.gripperEnvelope;
  if (!envelope) return;
  envelope.leftPoints = [];
  envelope.rightPoints = [];
  object.points.forEach((center, index) => {
    const axis = directionPoint(trackVectorCoordinates(
      object.track.gripper_axes[index] || [0, 1, 0],
    ));
    if (axis.lengthSq() < 1e-10) axis.set(0, 0, -1);
    axis.normalize();
    const rawOpening = Math.max(0, Number(object.track.gripper_openings[index] || 0));
    const opening = object.track.gripper_opening_unit === "normalized"
      ? rawOpening * normalizedGripperGlyphWidth(object)
      : rawOpening;
    const halfOpening = opening / 2.0;
    envelope.leftPoints.push(center.clone().addScaledVector(axis, halfOpening));
    envelope.rightPoints.push(center.clone().addScaledVector(axis, -halfOpening));
  });
}

function normalizedGripperGlyphWidth(object) {
  if (!object.points.length) return 0.05;
  const box = new THREE.Box3().setFromPoints(object.points);
  const extent = Math.max(...box.getSize(new THREE.Vector3()).toArray(), 0.2);
  return clamp(extent * 0.12, 0.03, 0.08);
}

function updateGripperEnvelope(object, sample) {
  const envelope = object.gripperEnvelope;
  if (!envelope) return;
  const left = envelope.leftPoints[sample];
  const right = envelope.rightPoints[sample];
  if (!left || !right) return;
  envelope.crossbarGeometry.setFromPoints([left, right]);
  envelope.endpointsGeometry.setFromPoints([left, right]);
}

function createArticulation(track, color) {
  if (!track.articulation_points?.length || !track.articulation_edges?.length) return null;
  const bonesGeometry = new THREE.BufferGeometry();
  const jointsGeometry = new THREE.BufferGeometry();
  const opacity = track.source_type === "action" ? 0.62 : 0.96;
  const bones = new THREE.LineSegments(
    bonesGeometry,
    new THREE.LineBasicMaterial({ color, transparent: true, opacity }),
  );
  const joints = new THREE.Points(
    jointsGeometry,
    new THREE.PointsMaterial({
      color,
      size: track.source_type === "action" ? 4 : 5,
      sizeAttenuation: false,
      transparent: true,
      opacity,
    }),
  );
  return { bonesGeometry, jointsGeometry, bones, joints, allPoints: [], objects: [bones, joints] };
}

function rebuildArticulation(object) {
  const articulation = object.articulation;
  if (!articulation) return;
  articulation.allPoints = object.track.articulation_points.flatMap((_, index) =>
    articulationCoordinates(object.track, index).map(worldPoint));
}

function updateArticulation(object, sample) {
  const articulation = object.articulation;
  if (!articulation) return;
  const framePoints = articulationCoordinates(object.track, sample).map(worldPoint);
  articulation.jointsGeometry.setFromPoints(framePoints);
  const segments = [];
  object.track.articulation_edges.forEach(([start, end]) => {
    if (framePoints[start] && framePoints[end]) segments.push(framePoints[start], framePoints[end]);
  });
  articulation.bonesGeometry.setFromPoints(segments);
}

function createTrackMarker(track, color) {
  if (track.source_type === "action") {
    return new THREE.Mesh(
      new THREE.OctahedronGeometry(0.006, 0),
      new THREE.MeshBasicMaterial({ color, wireframe: true, transparent: true, opacity: 0.95 }),
    );
  }
  return new THREE.Mesh(
    new THREE.SphereGeometry(0.0045, 14, 8),
    new THREE.MeshBasicMaterial({ color }),
  );
}

let world;
try {
  world = new WorldScene(elements.world);
} catch (error) {
  showError(`三维场景启动失败：${error.message}`);
}

async function fetchJson(url, options = undefined) {
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `${response.status} ${response.statusText}`);
  return payload;
}

async function loadCatalog() {
  setLoading(true, "读取数据源");
  try {
    const catalog = await fetchJson("/api/catalog");
    state.catalog = catalog.sources;
    state.editable = Boolean(catalog.editable);
    state.materializable = Boolean(catalog.materializable);
    elements.annotationStudio.classList.toggle("read-only", !state.editable);
    elements.source.replaceChildren(...catalog.sources.map((source) => option(source.id, source.label)));
    state.sourceId = catalog.sources[0]?.id || "";
    elements.source.value = state.sourceId;
    await loadEpisodes();
    elements.connection.classList.add("is-online");
    elements.connection.lastChild.textContent = "已连接";
    elements.root.dataset.ready = "true";
  } catch (error) {
    showError(`无法读取数据：${error.message}`);
  } finally {
    setLoading(false);
  }
}

async function loadEpisodes() {
  stopPlayback();
  setLoading(true, "读取回合索引");
  state.sourceId = elements.source.value;
  const payload = await fetchJson(`/api/episodes?source=${encodeURIComponent(state.sourceId)}&limit=500`);
  state.episodes = payload.items;
  elements.episode.replaceChildren(...payload.items.map((item) => option(
    String(item.index),
    `${item.label}${item.recommended ? " · 推荐" : ""} · ${trimText(item.instruction, 42)}`,
  )));
  state.episodeIndex = payload.default_index ?? payload.items[0]?.index ?? 0;
  elements.episode.value = String(state.episodeIndex);
  await loadEpisode();
}

async function loadEpisode() {
  setLoading(true, "格式化轨迹");
  stopPlayback();
  try {
    state.episodeIndex = Number(elements.episode.value || 0);
    const params = new URLSearchParams({ source: state.sourceId, episode: String(state.episodeIndex) });
    const requestedSource = state.sourceId;
    const requestedEpisode = state.episodeIndex;
    const episode = await fetchJson(`/api/episode?${params}`);
    if (state.sourceId !== requestedSource || state.episodeIndex !== requestedEpisode) return;
    const annotation = await fetchJson(`/api/annotation?${params}`);
    if (state.sourceId !== requestedSource || state.episodeIndex !== requestedEpisode) return;
    state.episode = episode;
    state.annotation = annotation;
    state.annotationHistory = [];
    state.annotationFuture = [];
    state.annotationLocalVersion = 0;
    state.annotationDirty = false;
    state.annotationSaving = false;
    state.annotationSavePending = false;
    state.selectedSubtaskId = annotation.subtasks[0]?.id || "";
    state.selectedSegmentId = "";
    state.frame = 0;
    state.visibleTrackSources = new Set(state.episode.trajectories.map((track) => track.source_type));
    state.visibleTrackCategories = new Set(state.episode.trajectories.map((track) => track.category));
    state.visibleCameras = new Set(state.episode.cameras.map((camera) => camera.id));
    renderEpisode();
    requestAnimationFrame(() => world?.fit());
  } catch (error) {
    showError(`回合载入失败：${error.message}`);
  } finally {
    setLoading(false);
  }
}

function renderEpisode() {
  const episode = state.episode;
  const source = state.catalog.find((item) => item.id === state.sourceId);
  elements.sourceKind.textContent = `${TASK_LABELS[episode.task_type] || episode.task_type} · ${source?.profile || "自动识别"}`;
  elements.episodeLabel.textContent = state.episodes.find((item) => item.index === state.episodeIndex)?.label || `回合 ${episode.episode_id}`;
  elements.instruction.textContent = episode.instruction || "无任务文本";
  elements.factFrames.textContent = numberFormat(episode.frame_count);
  elements.factFps.textContent = `${formatNumber(episode.fps)} Hz`;
  elements.factRobot.textContent = episode.robot_type || "未知";
  elements.trackCount.textContent = episode.trajectories.length;
  elements.cameraCount.textContent = episode.cameras.length;
  elements.cameraPanelTitle.textContent = episode.cameras.length === 1 ? "单镜头" : "多镜头";
  elements.cameraPanel.setAttribute(
    "aria-label",
    episode.cameras.length === 1 ? "同步单相机画面" : "同步多相机画面",
  );
  elements.sceneCoordinate.textContent = coordinateModeLabel();
  elements.signalBand.hidden = episode.signals.length === 0;
  elements.slider.max = Math.max(0, episode.frame_count - 1);
  elements.slider.value = "0";
  elements.exportLink.href = `/api/export?source=${encodeURIComponent(state.sourceId)}&episode=${state.episodeIndex}`;
  renderTrackToggles();
  renderCameraToggles();
  renderCameraGrid();
  renderFormatTable();
  renderPlanes();
  renderSignals();
  world?.load(episode);
  renderAnnotationStudio();
  updateFrame(0, true);
}

const ANNOTATION_COLORS = ["#247d70", "#d46b45", "#4f7fc4", "#b65e86", "#8a6bb8", "#7a913d", "#ba8a24", "#4f929f"];

function annotationParams() {
  return new URLSearchParams({ source: state.sourceId, episode: String(state.episodeIndex) });
}

function cloneAnnotation(value = state.annotation) {
  return value == null ? null : JSON.parse(JSON.stringify(value));
}

function renderAnnotationStudio() {
  const annotation = state.annotation;
  if (!annotation || !state.episode) return;
  const disabled = !state.editable;
  if (document.activeElement !== elements.annotationTask) elements.annotationTask.value = annotation.task || "";
  elements.annotationTask.disabled = disabled;
  elements.subtaskInput.disabled = disabled;
  elements.noteInput.disabled = disabled;
  elements.cropIn.disabled = disabled;
  elements.cropOut.disabled = disabled;
  elements.cropReset.disabled = disabled;
  elements.addSegment.disabled = disabled || annotation.subtasks.length === 0;
  elements.saveAnnotation.disabled = disabled || !state.annotationDirty;
  elements.annotationExport.href = `/api/annotation/export?${annotationParams()}`;
  elements.annotationExport.hidden = false;
  elements.materialize.disabled = !state.materializable || state.annotationSaving;
  renderAnnotationRuler();
  renderSubtaskList();
  renderAnnotationTracks();
  renderFrameNotes();
  renderBoxList();
  renderAnnotationSelections();
  updateAnnotationHistoryButtons();
  updateAnnotationPlayhead();
  if (!state.annotationSaving && !state.annotationDirty) {
    setAnnotationSaveStatus(
      disabled ? "只读" : annotation.revision ? `已保存 · r${annotation.revision}` : "未修改",
    );
  }
}

function renderAnnotationRuler() {
  const frameCount = Math.max(1, state.episode.frame_count);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((fraction) => {
    const tick = document.createElement("span");
    const frame = Math.min(frameCount - 1, Math.round((frameCount - 1) * fraction));
    tick.textContent = `${frame + 1}`;
    return tick;
  });
  elements.rulerTicks.replaceChildren(...ticks);
}

function renderSubtaskList() {
  const annotation = state.annotation;
  const rows = annotation.subtasks.map((subtask, index) => {
    const row = document.createElement("div");
    row.className = `subtask-item${subtask.id === state.selectedSubtaskId ? " selected" : ""}`;
    row.style.setProperty("--subtask-color", subtask.color);
    const color = document.createElement("i");
    const label = document.createElement("span");
    label.textContent = subtask.label || "未命名子任务";
    label.title = "双击编辑子任务名称";
    label.addEventListener("dblclick", (event) => {
      event.stopPropagation();
      startSubtaskLabelEdit(row, label, subtask);
    });
    const summary = subtaskOutcomeSummary(subtask.id);
    const status = document.createElement("b");
    status.className = `subtask-status ${summary.tone}`;
    status.textContent = summary.label;
    status.title = summary.title;
    status.hidden = !summary.label;
    row.addEventListener("click", () => {
      state.selectedSubtaskId = subtask.id;
      state.selectedSegmentId = "";
      renderAnnotationSelections();
      renderSubtaskList();
      renderAnnotationTracks();
    });
    const moveUp = document.createElement("button");
    moveUp.type = "button";
    moveUp.textContent = "↑";
    moveUp.title = "前移子任务";
    moveUp.disabled = !state.editable || index === 0;
    moveUp.addEventListener("click", (event) => {
      event.stopPropagation();
      moveSubtask(subtask.id, -1);
    });
    const moveDown = document.createElement("button");
    moveDown.type = "button";
    moveDown.textContent = "↓";
    moveDown.title = "后移子任务";
    moveDown.disabled = !state.editable || index === annotation.subtasks.length - 1;
    moveDown.addEventListener("click", (event) => {
      event.stopPropagation();
      moveSubtask(subtask.id, 1);
    });
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.title = "删除子任务及其片段";
    remove.disabled = !state.editable;
    remove.addEventListener("click", (event) => {
      event.stopPropagation();
      mutateAnnotation((document) => {
        document.subtasks = document.subtasks.filter((item) => item.id !== subtask.id);
        const removed = new Set(document.segments.filter((segment) => segment.track_id === subtask.id).map((segment) => segment.id));
        document.segments = document.segments.filter((segment) => segment.track_id !== subtask.id);
        delete document.subtask_records[subtask.id];
        removed.forEach((segmentId) => delete document.segment_outcomes[segmentId]);
      });
      state.selectedSubtaskId = annotation.subtasks.find((item) => item.id !== subtask.id)?.id || "";
      state.selectedSegmentId = "";
      renderAnnotationStudio();
    });
    row.append(color, label, status, moveUp, moveDown, remove);
    return row;
  });
  if (!rows.length) {
    const empty = document.createElement("div");
    empty.className = "channel-empty";
    empty.textContent = "暂无子任务";
    rows.push(empty);
  }
  elements.subtaskList.replaceChildren(...rows);
}

function subtaskOutcomeSummary(trackId) {
  const attempts = state.annotation.segments
    .filter((segment) => segment.track_id === trackId)
    .map((segment) => state.annotation.segment_outcomes[segment.id]?.status)
    .filter(Boolean);
  if (attempts.includes("success") && attempts.includes("execution_failure")) {
    return { label: "失败后成功", tone: "success", title: "该子任务经过失败重试后成功" };
  }
  if (attempts.includes("success")) return { label: "成功", tone: "success", title: "至少一次尝试成功" };
  if (attempts.includes("execution_failure")) return { label: "失败", tone: "failure", title: "所有已标记尝试均失败" };
  const record = state.annotation.subtask_records[trackId];
  if (record?.status === "success") return { label: "成功", tone: "success", title: "子任务成功" };
  if (record?.status === "execution_failure") return { label: "失败", tone: "failure", title: "子任务执行失败" };
  if (record?.status === "not_applicable") return { label: "不适用", tone: "muted", title: "此子任务不属于当前回合" };
  if (record?.status === "skipped") {
    const reordered = state.annotation.ordering === "permutable" && record.goal_met_elsewhere;
    return reordered
      ? { label: "换序完成", tone: "review", title: "该步骤被跳过，但目标由其他步骤完成" }
      : { label: "跳过", tone: "failure", title: "该子任务被跳过" };
  }
  return { label: "", tone: "", title: "" };
}

function moveSubtask(subtaskId, delta) {
  mutateAnnotation((document) => {
    const index = document.subtasks.findIndex((item) => item.id === subtaskId);
    const target = index + delta;
    if (index < 0 || target < 0 || target >= document.subtasks.length) return;
    const [subtask] = document.subtasks.splice(index, 1);
    document.subtasks.splice(target, 0, subtask);
  });
}

function startSubtaskLabelEdit(_row, label, subtask) {
  if (!state.editable) return;
  const input = document.createElement("input");
  input.className = "subtask-label-edit";
  input.value = subtask.label;
  input.maxLength = 2000;
  label.replaceWith(input);
  input.focus();
  input.select();
  let finished = false;
  const finish = (commit) => {
    if (finished) return;
    finished = true;
    const value = input.value.trim();
    if (commit && value && value !== subtask.label) {
      const previousLabel = subtask.label;
      mutateAnnotation((document) => {
        const target = document.subtasks.find((item) => item.id === subtask.id);
        if (target) target.label = value;
        document.segments
          .filter((segment) => segment.track_id === subtask.id && segment.label === previousLabel)
          .forEach((segment) => { segment.label = value; });
      });
    } else {
      renderSubtaskList();
    }
  };
  input.addEventListener("click", (event) => event.stopPropagation());
  input.addEventListener("blur", () => finish(true));
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") finish(true);
    if (event.key === "Escape") finish(false);
  });
}

function renderAnnotationTracks() {
  const annotation = state.annotation;
  const rows = annotation.subtasks.map((subtask) => {
    const row = document.createElement("div");
    row.className = "annotation-track";
    const label = document.createElement("div");
    label.className = `annotation-track-label${subtask.id === state.selectedSubtaskId ? " selected" : ""}`;
    label.style.setProperty("--subtask-color", subtask.color);
    label.innerHTML = `<i></i><span>${escapeHtml(subtask.label || "未命名")}</span>`;
    label.addEventListener("click", () => {
      state.selectedSubtaskId = subtask.id;
      state.selectedSegmentId = "";
      renderAnnotationStudio();
    });
    const lane = document.createElement("div");
    lane.className = "annotation-track-lane";
    lane.dataset.trackId = subtask.id;
    lane.addEventListener("click", (event) => {
      if (event.target.closest(".annotation-segment")) return;
      state.selectedSubtaskId = subtask.id;
      state.selectedSegmentId = "";
      seekAnnotationFrame(annotationFrameFromEvent(event, lane));
      renderAnnotationStudio();
    });
    lane.addEventListener("dblclick", (event) => {
      if (!state.editable || event.target.closest(".annotation-segment")) return;
      state.selectedSubtaskId = subtask.id;
      addSegment(annotationFrameFromEvent(event, lane));
    });
    annotation.segments.filter((segment) => segment.track_id === subtask.id).forEach((segment) => {
      lane.append(createSegmentElement(segment, subtask));
    });
    row.append(label, lane);
    return row;
  });
  if (!rows.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "新增子任务后开始划分片段";
    rows.push(empty);
  }
  elements.annotationTracks.replaceChildren(...rows);
}

function createSegmentElement(segment, subtask) {
  const element = document.createElement("div");
  element.className = `annotation-segment${segment.id === state.selectedSegmentId ? " selected" : ""}`;
  element.dataset.segmentId = segment.id;
  element.style.setProperty("--segment-color", subtask.color);
  const startHandle = document.createElement("i");
  startHandle.className = "segment-handle start";
  startHandle.dataset.dragMode = "start";
  const text = document.createElement("span");
  text.textContent = segment.label || subtask.label;
  const endHandle = document.createElement("i");
  endHandle.className = "segment-handle end";
  endHandle.dataset.dragMode = "end";
  element.append(startHandle, text, endHandle);
  positionSegmentElement(element, segment);
  element.title = `${segment.start_frame + 1}–${segment.end_frame + 1} · ${segment.label || subtask.label}`;
  element.addEventListener("click", (event) => {
    event.stopPropagation();
    state.selectedSubtaskId = subtask.id;
    state.selectedSegmentId = segment.id;
    seekAnnotationFrame(segment.start_frame);
    renderAnnotationSelections();
    renderSubtaskList();
    document.querySelectorAll(".annotation-segment").forEach((item) => {
      item.classList.toggle("selected", item.dataset.segmentId === segment.id);
    });
  });
  element.addEventListener("pointerdown", (event) => startSegmentDrag(event, element, segment));
  return element;
}

function positionSegmentElement(element, segment) {
  const frameCount = Math.max(1, state.episode.frame_count);
  element.style.left = `${segment.start_frame / frameCount * 100}%`;
  element.style.width = `${Math.max(1, segment.end_frame - segment.start_frame + 1) / frameCount * 100}%`;
}

function startSegmentDrag(event, element, segment) {
  if (!state.editable || event.button !== 0) return;
  event.preventDefault();
  event.stopPropagation();
  state.selectedSubtaskId = segment.track_id;
  state.selectedSegmentId = segment.id;
  const mode = event.target.dataset.dragMode || "move";
  const lane = element.parentElement;
  const startX = event.clientX;
  const original = { start: segment.start_frame, end: segment.end_frame };
  const bounds = availableSegmentGaps(segment.id).find((gap) => (
    gap.start <= original.start && gap.end >= original.end
  )) || {
    start: state.annotation.crop.start_frame,
    end: state.annotation.crop.end_frame,
  };
  recordAnnotationHistory();
  element.setPointerCapture(event.pointerId);
  const move = (moveEvent) => {
    const delta = Math.round((moveEvent.clientX - startX) / Math.max(1, lane.clientWidth) * state.episode.frame_count);
    if (mode === "start") {
      segment.start_frame = clamp(original.start + delta, bounds.start, segment.end_frame);
    } else if (mode === "end") {
      segment.end_frame = clamp(original.end + delta, segment.start_frame, bounds.end);
    } else {
      const duration = original.end - original.start;
      const start = clamp(original.start + delta, bounds.start, bounds.end - duration);
      segment.start_frame = start;
      segment.end_frame = start + duration;
    }
    positionSegmentElement(element, segment);
    element.title = `${segment.start_frame + 1}–${segment.end_frame + 1} · ${segment.label || "片段"}`;
  };
  const finish = () => {
    element.removeEventListener("pointermove", move);
    element.removeEventListener("pointerup", finish);
    element.removeEventListener("pointercancel", finish);
    markAnnotationChanged();
    renderAnnotationStudio();
  };
  element.addEventListener("pointermove", move);
  element.addEventListener("pointerup", finish);
  element.addEventListener("pointercancel", finish);
}

function renderFrameNotes() {
  const notes = [...state.annotation.notes].sort((left, right) => left.frame - right.frame);
  elements.noteCount.textContent = String(notes.length);
  const rows = notes.map((note) => {
    const row = document.createElement("div");
    row.className = "note-item";
    const frame = document.createElement("button");
    frame.type = "button";
    frame.className = "note-frame";
    frame.textContent = `F${note.frame + 1}`;
    frame.addEventListener("click", () => seekAnnotationFrame(note.frame));
    const text = document.createElement("span");
    text.textContent = note.text;
    text.title = "双击编辑备注";
    text.addEventListener("dblclick", () => startFrameNoteEdit(text, note));
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.title = "删除备注";
    remove.disabled = !state.editable;
    remove.addEventListener("click", () => mutateAnnotation((document) => {
      document.notes = document.notes.filter((item) => item.id !== note.id);
    }));
    row.append(frame, text, remove);
    return row;
  });
  if (!rows.length) {
    const empty = document.createElement("div");
    empty.className = "channel-empty";
    empty.textContent = "当前回合没有帧备注";
    rows.push(empty);
  }
  elements.noteList.replaceChildren(...rows);
}

function startFrameNoteEdit(text, note) {
  if (!state.editable) return;
  const input = document.createElement("input");
  input.className = "note-edit";
  input.value = note.text;
  input.maxLength = 20000;
  text.replaceWith(input);
  input.focus();
  input.select();
  let finished = false;
  const finish = (commit) => {
    if (finished) return;
    finished = true;
    const value = input.value.trim();
    if (commit && value && value !== note.text) {
      mutateAnnotation((document) => {
        const target = document.notes.find((item) => item.id === note.id);
        if (target) target.text = value;
      });
    } else {
      renderFrameNotes();
    }
  };
  input.addEventListener("blur", () => finish(true));
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") finish(true);
    if (event.key === "Escape") finish(false);
  });
}

function renderBoxList() {
  const boxes = state.annotation.boxes.filter((box) => box.frame === state.frame);
  elements.boxCount.textContent = String(boxes.length);
  elements.bboxLabel.disabled = !state.editable;
  elements.bboxDraw.disabled = !state.editable || state.episode.cameras.length === 0;
  elements.bboxDraw.classList.toggle("active", state.bboxDrawing);
  elements.bboxDraw.textContent = state.bboxDrawing ? "取消" : "框选";
  const chips = boxes.map((box) => {
    const chip = document.createElement("span");
    chip.className = "bbox-chip";
    const camera = state.episode.cameras.find((item) => item.id === box.camera_id);
    chip.append(document.createTextNode(`${box.label || "对象"} · ${camera?.label || box.camera_id}`));
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.title = "删除框";
    remove.disabled = !state.editable;
    remove.addEventListener("click", () => mutateAnnotation((document) => {
      document.boxes = document.boxes.filter((item) => item.id !== box.id);
    }));
    chip.append(remove);
    return chip;
  });
  elements.bboxList.replaceChildren(...chips);
  renderFrameBoxes();
}

function renderFrameBoxes() {
  document.querySelectorAll(".camera-feed").forEach((figure) => {
    let layer = figure.querySelector(".bbox-layer");
    if (!layer) {
      layer = document.createElement("div");
      layer.className = "bbox-layer";
      layer.addEventListener("pointerdown", (event) => startBoxDrawing(event, layer));
      figure.append(layer);
    }
    layer.classList.toggle("drawing", state.bboxDrawing && state.editable);
    layer.replaceChildren(...(state.annotation?.boxes || [])
      .filter((box) => box.frame === state.frame && box.camera_id === figure.dataset.camera)
      .map((box) => {
        const element = document.createElement("div");
        element.className = "studio-bbox";
        element.style.setProperty("--bbox-color", box.color);
        element.style.left = `${box.x * 100}%`;
        element.style.top = `${box.y * 100}%`;
        element.style.width = `${box.width * 100}%`;
        element.style.height = `${box.height * 100}%`;
        const label = document.createElement("span");
        label.textContent = box.label || "对象";
        element.append(label);
        return element;
      }));
  });
}

function startBoxDrawing(event, layer) {
  if (!state.editable || !state.bboxDrawing || event.button !== 0) return;
  event.preventDefault();
  const rect = layer.getBoundingClientRect();
  const startX = clamp((event.clientX - rect.left) / Math.max(1, rect.width), 0, 1);
  const startY = clamp((event.clientY - rect.top) / Math.max(1, rect.height), 0, 1);
  const draft = document.createElement("div");
  draft.className = "studio-bbox draft";
  draft.style.setProperty("--bbox-color", "#d46b45");
  layer.append(draft);
  layer.setPointerCapture(event.pointerId);
  let latestX = startX;
  let latestY = startY;
  const move = (moveEvent) => {
    latestX = clamp((moveEvent.clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    latestY = clamp((moveEvent.clientY - rect.top) / Math.max(1, rect.height), 0, 1);
    draft.style.left = `${Math.min(startX, latestX) * 100}%`;
    draft.style.top = `${Math.min(startY, latestY) * 100}%`;
    draft.style.width = `${Math.abs(latestX - startX) * 100}%`;
    draft.style.height = `${Math.abs(latestY - startY) * 100}%`;
  };
  const finish = () => {
    layer.removeEventListener("pointermove", move);
    layer.removeEventListener("pointerup", finish);
    layer.removeEventListener("pointercancel", cancel);
    const width = Math.abs(latestX - startX);
    const height = Math.abs(latestY - startY);
    state.bboxDrawing = false;
    if (width >= 0.01 && height >= 0.01) {
      mutateAnnotation((document) => document.boxes.push({
        id: uniqueAnnotationId("box", document.boxes),
        frame: state.frame,
        camera_id: layer.parentElement.dataset.camera,
        x: Math.min(startX, latestX),
        y: Math.min(startY, latestY),
        width,
        height,
        label: elements.bboxLabel.value.trim() || "对象",
        color: "#d46b45",
      }));
    } else {
      renderBoxList();
    }
  };
  const cancel = () => {
    layer.removeEventListener("pointermove", move);
    layer.removeEventListener("pointerup", finish);
    layer.removeEventListener("pointercancel", cancel);
    draft.remove();
    state.bboxDrawing = false;
    renderBoxList();
  };
  layer.addEventListener("pointermove", move);
  layer.addEventListener("pointerup", finish);
  layer.addEventListener("pointercancel", cancel);
}

function renderAnnotationSelections() {
  const annotation = state.annotation;
  const segment = annotation.segments.find((item) => item.id === state.selectedSegmentId);
  const subtask = annotation.subtasks.find((item) => item.id === (segment?.track_id || state.selectedSubtaskId));
  elements.deleteSegment.disabled = !state.editable || !segment;
  elements.selectedSegmentLabel.textContent = segment
    ? `${subtask?.label || "片段"} · F${segment.start_frame + 1}–F${segment.end_frame + 1}`
    : subtask ? `当前子任务：${subtask.label}` : "未选择片段";
  const target = selectedOutcomeTarget();
  const record = target?.record || {};
  elements.outcomeEditor.hidden = !target;
  document.querySelectorAll("[data-outcome-status]").forEach((button) => {
    const trackOnly = ["skipped", "not_applicable"].includes(button.dataset.outcomeStatus);
    button.hidden = Boolean(target?.isSegment && trackOnly);
    button.disabled = !state.editable || !target;
    button.classList.toggle("active", button.dataset.outcomeStatus === record.status);
  });
  elements.failureModeRow.hidden = record.status !== "execution_failure";
  document.querySelectorAll("[data-failure-mode]").forEach((input) => {
    input.disabled = !state.editable || !target;
    input.checked = (record.failure_modes || []).includes(input.dataset.failureMode);
  });
  if (document.activeElement !== elements.outcomePredicate) {
    elements.outcomePredicate.value = record.predicate || "";
  }
  if (document.activeElement !== elements.outcomeLesson) {
    elements.outcomeLesson.value = record.lesson || "";
  }
  elements.outcomePredicate.disabled = !state.editable || !target;
  elements.outcomeLesson.disabled = !state.editable || !target;
  elements.goalMetElsewhereLabel.hidden = !target || target.isSegment || record.status !== "skipped";
  elements.goalMetElsewhere.disabled = !state.editable || !target;
  elements.goalMetElsewhere.checked = Boolean(record.goal_met_elsewhere);
  document.querySelectorAll("[data-ordering]").forEach((button) => {
    const active = annotation.ordering === button.dataset.ordering;
    button.disabled = !state.editable;
    button.setAttribute("aria-pressed", String(active));
  });
  document.querySelectorAll("[data-episode-outcome]").forEach((button) => {
    button.disabled = !state.editable;
    button.classList.toggle("active", annotation.tags.outcome === button.dataset.episodeOutcome);
  });
}

function selectedOutcomeTarget() {
  if (!state.annotation) return null;
  const segment = state.annotation.segments.find((item) => item.id === state.selectedSegmentId);
  if (segment) {
    return {
      key: segment.id,
      records: state.annotation.segment_outcomes,
      record: state.annotation.segment_outcomes[segment.id] || {},
      isSegment: true,
    };
  }
  const subtask = state.annotation.subtasks.find((item) => item.id === state.selectedSubtaskId);
  if (!subtask) return null;
  return {
    key: subtask.id,
    records: state.annotation.subtask_records,
    record: state.annotation.subtask_records[subtask.id] || {},
    isSegment: false,
  };
}

function mutateSelectedOutcome(mutator) {
  const selected = selectedOutcomeTarget();
  if (!selected) return;
  mutateAnnotation((document) => {
    const records = selected.isSegment ? document.segment_outcomes : document.subtask_records;
    const current = records[selected.key] || {
      status: null,
      failure_modes: [],
      goal_met_elsewhere: null,
      predicate: null,
      lesson: null,
      confidence: null,
      source: "human",
    };
    mutator(current);
    current.source = "human";
    records[selected.key] = current;
  });
}

function updateAnnotationPlayhead() {
  if (!state.annotation || !state.episode) return;
  const frameCount = Math.max(1, state.episode.frame_count);
  const denominator = Math.max(1, frameCount - 1);
  elements.annotationPlayhead.style.left = `${state.frame / denominator * 100}%`;
  const crop = state.annotation.crop;
  elements.cropWindow.style.left = `${crop.start_frame / frameCount * 100}%`;
  elements.cropWindow.style.width = `${(crop.end_frame - crop.start_frame + 1) / frameCount * 100}%`;
  elements.cropRangeLabel.textContent = `F${crop.start_frame + 1}–F${crop.end_frame + 1} · ${((crop.end_frame - crop.start_frame + 1) / Math.max(state.episode.fps, 1e-6)).toFixed(2)} s`;
}

function annotationFrameFromEvent(event, element) {
  const rect = element.getBoundingClientRect();
  const fraction = clamp((event.clientX - rect.left) / Math.max(1, rect.width), 0, 0.999999);
  return clamp(Math.floor(fraction * state.episode.frame_count), 0, state.episode.frame_count - 1);
}

function seekAnnotationFrame(frame) {
  stopPlayback(false);
  updateFrame(frame, true);
}

function recordAnnotationHistory() {
  if (!state.annotation) return;
  state.annotationHistory.push(cloneAnnotation());
  if (state.annotationHistory.length > 80) state.annotationHistory.shift();
  state.annotationFuture = [];
  updateAnnotationHistoryButtons();
}

function mutateAnnotation(mutator, { history = true, render = true } = {}) {
  if (!state.editable || !state.annotation) return;
  if (history) recordAnnotationHistory();
  mutator(state.annotation);
  markAnnotationChanged();
  if (render) renderAnnotationStudio();
}

function markAnnotationChanged() {
  state.annotationLocalVersion += 1;
  state.annotationDirty = true;
  state.annotationSavePending = true;
  state.annotationSaveBlocked = false;
  elements.saveAnnotation.disabled = false;
  setAnnotationSaveStatus("未保存", "dirty");
  queueAnnotationSave();
}

function queueAnnotationSave(delay = 650) {
  if (!state.editable || state.annotationSaveBlocked) return;
  clearTimeout(state.annotationSaveTimer);
  state.annotationSaveTimer = setTimeout(() => persistAnnotation(), delay);
}

async function persistAnnotation() {
  clearTimeout(state.annotationSaveTimer);
  if (!state.editable || !state.annotation || !state.annotationDirty) return true;
  if (state.annotationSaving) {
    state.annotationSavePending = true;
    return false;
  }
  state.annotationSaving = true;
  state.annotationSavePending = false;
  const sourceId = state.sourceId;
  const episodeIndex = state.episodeIndex;
  const localVersion = state.annotationLocalVersion;
  const snapshot = cloneAnnotation();
  setAnnotationSaveStatus("保存中");
  try {
    const saved = await fetchJson(`/api/annotation?${annotationParams()}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(snapshot),
    });
    if (state.sourceId !== sourceId || state.episodeIndex !== episodeIndex || !state.annotation) return true;
    state.annotation.revision = saved.revision;
    state.annotation.updated_at = saved.updated_at;
    state.annotationDirty = state.annotationLocalVersion !== localVersion;
    state.annotationSaveBlocked = false;
    elements.saveAnnotation.disabled = !state.annotationDirty;
    setAnnotationSaveStatus(state.annotationDirty ? "有新修改" : `已保存 · r${saved.revision}`, state.annotationDirty ? "dirty" : "");
    if (state.annotationDirty) queueAnnotationSave(100);
    return true;
  } catch (error) {
    state.annotationDirty = true;
    state.annotationSaveBlocked = true;
    setAnnotationSaveStatus("保存冲突", "error");
    showError(`标注保存失败：${error.message}`);
    return false;
  } finally {
    state.annotationSaving = false;
    elements.materialize.disabled = !state.materializable;
  }
}

async function materializeAnnotation() {
  if (!state.materializable || !state.annotation) return;
  state.annotationSaveBlocked = false;
  if (state.annotationDirty && !(await persistAnnotation())) return;
  elements.materialize.disabled = true;
  const original = elements.materialize.textContent;
  elements.materialize.textContent = "物化中";
  setAnnotationSaveStatus("正在剪辑视频");
  try {
    const result = await fetchJson(`/api/materialize?${annotationParams()}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ revision: state.annotation.revision }),
    });
    setAnnotationSaveStatus(`已物化 · r${result.revision}`);
    showMessage(`已生成 ${result.path}`);
  } catch (error) {
    setAnnotationSaveStatus("物化失败", "error");
    showError(`数据物化失败：${error.message}`);
  } finally {
    elements.materialize.textContent = original;
    elements.materialize.disabled = !state.materializable;
  }
}

function setAnnotationSaveStatus(text, className = "") {
  elements.annotationSaveStatus.textContent = text;
  elements.annotationSaveStatus.className = `annotation-save-status${className ? ` ${className}` : ""}`;
}

function undoAnnotation() {
  if (!state.editable || !state.annotationHistory.length) return;
  state.annotationFuture.push(cloneAnnotation());
  const previous = state.annotationHistory.pop();
  previous.revision = state.annotation.revision;
  previous.updated_at = state.annotation.updated_at;
  state.annotation = previous;
  markAnnotationChanged();
  renderAnnotationStudio();
}

function redoAnnotation() {
  if (!state.editable || !state.annotationFuture.length) return;
  state.annotationHistory.push(cloneAnnotation());
  const next = state.annotationFuture.pop();
  next.revision = state.annotation.revision;
  next.updated_at = state.annotation.updated_at;
  state.annotation = next;
  markAnnotationChanged();
  renderAnnotationStudio();
}

function updateAnnotationHistoryButtons() {
  elements.undo.disabled = !state.editable || state.annotationHistory.length === 0;
  elements.redo.disabled = !state.editable || state.annotationFuture.length === 0;
}

function addSubtask(label) {
  const clean = label.trim();
  if (!clean) return;
  const id = uniqueAnnotationId("st", state.annotation.subtasks);
  mutateAnnotation((document) => {
    document.subtasks.push({ id, label: clean, color: ANNOTATION_COLORS[document.subtasks.length % ANNOTATION_COLORS.length] });
  });
  state.selectedSubtaskId = id;
  state.selectedSegmentId = "";
  elements.subtaskInput.value = "";
  renderAnnotationStudio();
}

function addSegment(frame = state.frame) {
  const subtask = state.annotation.subtasks.find((item) => item.id === state.selectedSubtaskId)
    || state.annotation.subtasks[0];
  if (!subtask) {
    showError("请先新增一个子任务");
    return;
  }
  const gaps = availableSegmentGaps();
  const target = gaps.find((gap) => gap.start <= frame && gap.end >= frame)
    || gaps.find((gap) => gap.start > frame)
    || gaps.at(-1);
  if (!target) {
    showError("裁剪区间已被片段占满");
    return;
  }
  const start = clamp(frame, target.start, target.end);
  const end = Math.min(target.end, start + Math.max(1, Math.round(state.episode.fps)) - 1);
  const id = uniqueAnnotationId("seg", state.annotation.segments);
  mutateAnnotation((document) => {
    document.segments.push({
      id,
      track_id: subtask.id,
      start_frame: start,
      end_frame: end,
      label: subtask.label,
      tags: {},
    });
  });
  state.selectedSubtaskId = subtask.id;
  state.selectedSegmentId = id;
  renderAnnotationStudio();
}

function availableSegmentGaps(excludeId = "") {
  const crop = state.annotation.crop;
  const occupied = state.annotation.segments
    .filter((segment) => segment.id !== excludeId)
    .map((segment) => ({
      start: Math.max(crop.start_frame, segment.start_frame),
      end: Math.min(crop.end_frame, segment.end_frame),
    }))
    .filter((segment) => segment.start <= segment.end)
    .sort((left, right) => left.start - right.start || left.end - right.end);
  const gaps = [];
  let cursor = crop.start_frame;
  for (const segment of occupied) {
    if (segment.start > cursor) gaps.push({ start: cursor, end: segment.start - 1 });
    cursor = Math.max(cursor, segment.end + 1);
  }
  if (cursor <= crop.end_frame) gaps.push({ start: cursor, end: crop.end_frame });
  return gaps;
}

function constrainSegmentsToCrop(document) {
  const removed = new Set();
  document.segments = document.segments.flatMap((segment) => {
    const start = Math.max(segment.start_frame, document.crop.start_frame);
    const end = Math.min(segment.end_frame, document.crop.end_frame);
    if (start > end) {
      removed.add(segment.id);
      return [];
    }
    return [{ ...segment, start_frame: start, end_frame: end }];
  });
  removed.forEach((segmentId) => delete document.segment_outcomes[segmentId]);
  if (removed.has(state.selectedSegmentId)) state.selectedSegmentId = "";
}

function deleteSelectedSegment() {
  const segmentId = state.selectedSegmentId;
  if (!segmentId) return;
  mutateAnnotation((document) => {
    document.segments = document.segments.filter((segment) => segment.id !== segmentId);
    delete document.segment_outcomes[segmentId];
  });
  state.selectedSegmentId = "";
  renderAnnotationStudio();
}

function uniqueAnnotationId(prefix, items) {
  const used = new Set(items.map((item) => item.id));
  let candidate;
  do {
    candidate = `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
  } while (used.has(candidate));
  return candidate;
}

function renderTrackToggles() {
  const sourceCounts = countTracksBy("source_type");
  const categoryCounts = countTracksBy("category");
  elements.trackSourceToggles.replaceChildren(...["state", "action"].map((source) => {
    const label = document.createElement("label");
    label.className = "filter-toggle";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = Boolean(sourceCounts[source]);
    input.disabled = !sourceCounts[source];
    input.addEventListener("change", () => {
      input.checked ? state.visibleTrackSources.add(source) : state.visibleTrackSources.delete(source);
      applyTrackFilters();
    });
    const line = document.createElement("span");
    line.className = `source-line ${source}`;
    const text = document.createElement("span");
    text.textContent = TRACK_SOURCE_LABELS[source] || source;
    const count = document.createElement("small");
    count.textContent = sourceCounts[source] || 0;
    label.append(input, line, text, count);
    return label;
  }));
  const categories = Object.keys(categoryCounts).sort((left, right) => {
    const leftIndex = TRACK_CATEGORY_ORDER.indexOf(left);
    const rightIndex = TRACK_CATEGORY_ORDER.indexOf(right);
    return (leftIndex < 0 ? 999 : leftIndex) - (rightIndex < 0 ? 999 : rightIndex);
  });
  elements.trackCategoryToggles.replaceChildren(...categories.map((category) => {
    const label = document.createElement("label");
    label.className = "filter-toggle";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = true;
    input.addEventListener("change", () => {
      input.checked ? state.visibleTrackCategories.add(category) : state.visibleTrackCategories.delete(category);
      applyTrackFilters();
    });
    const swatch = document.createElement("span");
    swatch.className = "track-swatch";
    swatch.style.background = TRACK_CATEGORY_COLORS[category] || TRACK_CATEGORY_COLORS.other;
    const text = document.createElement("span");
    text.textContent = TRACK_CATEGORY_LABELS[category] || category;
    const count = document.createElement("small");
    count.textContent = categoryCounts[category];
    label.append(input, swatch, text, count);
    return label;
  }));
}

function countTracksBy(key) {
  return state.episode.trajectories.reduce((counts, track) => {
    const value = track[key] || "other";
    counts[value] = (counts[value] || 0) + 1;
    return counts;
  }, {});
}

function trackIsVisible(track) {
  return state.visibleTrackSources.has(track.source_type)
    && state.visibleTrackCategories.has(track.category);
}

function cameraAttachmentTrack(camera, episode = state.episode) {
  if (!camera.attachment_role || !episode) return null;
  const articulationOwner = episode.trajectories.find(
    (track) => track.source_type === "state"
      && track.articulation_points?.length
      && track.articulation_attachment_roles?.includes(camera.attachment_role),
  );
  if (articulationOwner) return articulationOwner;
  const candidates = episode.trajectories.filter(
    (track) => track.source_type === "state" && track.role === camera.attachment_role,
  );
  return candidates.find((track) => track.articulation_points?.length) || candidates[0] || null;
}

function cameraVisualColor(camera, episode = state.episode) {
  const owner = cameraAttachmentTrack(camera, episode);
  return owner
    ? (TRACK_CATEGORY_COLORS[owner.category] || TRACK_CATEGORY_COLORS.other)
    : UNATTACHED_CAMERA_COLOR;
}

function cameraAttachmentIsVisible(camera) {
  const owner = cameraAttachmentTrack(camera);
  return !owner || trackIsVisible(owner);
}

function cameraIsVisible(camera) {
  return state.visibleCameras.has(camera.id) && cameraAttachmentIsVisible(camera);
}

function applyTrackFilters() {
  state.episode.trajectories.forEach((track) => world?.setVisible(track.id, trackIsVisible(track)));
  world?.refreshCameraVisibility();
  const visible = state.episode.trajectories.filter(trackIsVisible).length;
  elements.trackCount.textContent = `${visible}/${state.episode.trajectories.length}`;
  renderPlanes();
  world?.fit();
}

function renderCameraToggles() {
  elements.cameraToggles.replaceChildren(...state.episode.cameras.map((camera) => {
    const label = document.createElement("label");
    label.className = "channel-toggle";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = true;
    input.addEventListener("change", () => {
      input.checked ? state.visibleCameras.add(camera.id) : state.visibleCameras.delete(camera.id);
      world?.setCameraVisible(camera.id, input.checked);
      renderCameraGrid();
      updateCameraFrames();
      world?.fit();
    });
    const icon = document.createElement("span");
    icon.className = "camera-glyph";
    icon.textContent = "●";
    icon.style.color = cameraVisualColor(camera);
    const text = document.createElement("span");
    const calibration = camera.calibration;
    text.innerHTML = `<b>${escapeHtml(camera.label)}</b><small data-camera-meta="${escapeHtml(camera.id)}">${escapeHtml(camera.source_kind)} · ${cameraCalibrationLabel(camera)}</small>`;
    label.append(input, icon, text);
    return label;
  }));
}

function renderCameraGrid() {
  const active = state.episode.cameras.filter((camera) => state.visibleCameras.has(camera.id));
  elements.cameraGrid.classList.toggle("single", active.length === 1);
  elements.cameraGrid.classList.remove("count-0", "count-1", "count-2", "count-3", "count-4");
  elements.cameraGrid.classList.add(`count-${Math.min(active.length, 4)}`);
  elements.cameraGrid.replaceChildren(...active.map((camera) => {
    const figure = document.createElement("figure");
    figure.className = `camera-feed source-${camera.source_kind}`;
    figure.dataset.camera = camera.id;
    figure.dataset.source = state.sourceId;
    figure.dataset.episode = String(state.episodeIndex);
    figure.dataset.targetFrame = String(state.frame);
    figure.dataset.loading = "false";
    const image = document.createElement("img");
    image.alt = `${camera.label}同步画面`;
    image.decoding = "async";
    image.addEventListener("load", () => completeCameraFrame(figure, true));
    image.addEventListener("error", () => completeCameraFrame(figure, false));
    if (camera.native_video) {
      const video = document.createElement("video");
      video.muted = true;
      video.playsInline = true;
      video.preload = "auto";
      video.disablePictureInPicture = true;
      video.dataset.blocked = "false";
      video.dataset.playPending = "false";
      const params = new URLSearchParams({
        source: state.sourceId,
        episode: String(state.episodeIndex),
        camera: camera.id,
      });
      video.src = `/api/video?${params}`;
      video.dataset.startSeconds = String(camera.video_start_seconds || 0);
      video.dataset.durationSeconds = String(state.episode.frame_count / Math.max(state.episode.fps, 1e-6));
      ["waiting", "stalled", "seeking"].forEach((eventName) => {
        video.addEventListener(eventName, () => { video.dataset.blocked = "true"; });
      });
      ["canplay", "playing", "seeked"].forEach((eventName) => {
        video.addEventListener(eventName, () => { video.dataset.blocked = "false"; });
      });
      video.addEventListener("error", () => {
        figure.dataset.nativeError = "true";
        figure.classList.remove("native-playing");
      });
      observePresentedFrames(video);
      figure.append(video);
    }
    const caption = document.createElement("figcaption");
    caption.innerHTML = `<span>${escapeHtml(camera.label)}</span><small>${escapeHtml(camera.key)}</small>`;
    figure.append(image, caption);
    return figure;
  }));
  if (!active.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "选择相机后显示同步画面";
    elements.cameraGrid.append(empty);
  }
  renderFrameBoxes();
}

function updateFrame(frame, forceCamera = false) {
  if (!state.episode) return;
  state.frame = clamp(Math.round(frame), 0, Math.max(0, state.episode.frame_count - 1));
  elements.slider.value = String(state.frame);
  elements.frameLabel.textContent = `帧 ${state.frame + 1} / ${state.episode.frame_count}`;
  elements.timeLabel.textContent = `${(state.frame / Math.max(state.episode.fps, 1e-6)).toFixed(2)} s`;
  world?.updateFrame(state.frame);
  updateCameraCalibrationLabels();
  updateGripperState();
  updatePlaneMarkers();
  updateSignalMarkers();
  if (forceCamera || !state.playing) {
    updateCameraFrames();
  } else if (state.frame % cameraStride() === 0) {
    updateCameraFrames(true);
  }
  refreshCameraFrameLabel();
  updateAnnotationPlayhead();
  if (state.annotation) {
    renderBoxList();
  }
}

function updateCameraCalibrationLabels() {
  state.episode.cameras.forEach((camera) => {
    const element = document.querySelector(`[data-camera-meta="${CSS.escape(camera.id)}"]`);
    if (!element) return;
    element.textContent = `${camera.source_kind} · ${cameraCalibrationLabel(camera)}`;
  });
}

function cameraCalibrationLabel(camera) {
  const calibration = camera.calibration;
  const resolution = camera.image_size?.length === 2
    ? `${camera.image_size[0]}×${camera.image_size[1]}` : "分辨率未知";
  const qualityLabels = {
    explicit: "显式标定",
    metadata: "元数据标定",
    synthetic: "演示标定",
    attachment_anchor_estimate: "安装锚点估计",
    registered_model: "注册安装链",
    unavailable: "不可辨识",
  };
  let positionText = "位置不可辨识";
  if (calibration?.positions?.length) {
    const sample = sampleIndex(calibration, state.frame);
    const positions = cameraPositions(camera);
    const position = positions[sample] || [0, 0, 0];
    const axes = state.originMode === "source" ? ["X", "Y", "Z"] : ["X前", "Y左", "Z上"];
    const coordinate = axes.map((axis, index) => `${axis} ${formatNumber(position[index])}`).join(" · ");
    const unit = state.originMode === "source" ? "源单位" : "m";
    positionText = `${coordinate} ${unit}（${qualityLabels[calibration.position_quality] || calibration.position_quality}）`;
  }
  const orientationText = calibration?.forward_vectors?.length && calibration?.up_vectors?.length
    ? `朝向${qualityLabels[calibration.orientation_quality] || calibration.orientation_quality}`
    : "朝向不可辨识";
  const fovText = calibration?.horizontal_fov_deg != null && calibration?.vertical_fov_deg != null
    ? `FOV ${formatNumber(calibration.horizontal_fov_deg)}° × ${formatNumber(calibration.vertical_fov_deg)}°（${qualityLabels[calibration.fov_quality] || calibration.fov_quality}）`
    : "FOV 不可辨识";
  const displayText = !calibration?.positions?.length
    ? " · 三维不显示（位置不可辨识）"
    : !calibration?.forward_vectors?.length || !calibration?.up_vectors?.length
      ? " · 三维仅显示位置"
      : calibration?.horizontal_fov_deg == null || calibration?.vertical_fov_deg == null
        ? " · 三维显示位置与朝向，FOV 不可辨识"
        : " · 三维方锥使用标定几何";
  return `${resolution} · ${positionText} · ${orientationText} · ${fovText}${displayText}`;
}

function cameraHasOrientation(camera) {
  const calibration = camera.calibration;
  return Boolean(
    calibration?.positions?.length
    && calibration?.forward_vectors?.length
    && calibration?.up_vectors?.length
  );
}

function cameraHasFrustum(camera) {
  return Boolean(
    cameraHasOrientation(camera)
    && camera.calibration?.horizontal_fov_deg != null
    && camera.calibration?.vertical_fov_deg != null
  );
}

function cameraHasPosition(camera) {
  return Boolean(camera.calibration?.positions?.length);
}

function updateGripperState() {
  const grippers = state.episode.trajectories.filter((track) =>
    track.source_type === "state" && track.gripper_openings?.length);
  if (!grippers.length) {
    elements.sceneGripperState.textContent = "";
    elements.sceneGripperState.hidden = true;
    return;
  }
  const measurements = grippers.map((track) => {
    const sample = sampleIndex(track, state.frame);
    const opening = Number(track.gripper_openings[sample] || 0);
    const maximum = Math.max(...track.gripper_openings.map(Number), 0);
    const fraction = track.gripper_opening_unit === "normalized"
      ? clamp(opening, 0, 1)
      : maximum > 1e-8 ? opening / maximum : 0;
    return { track, opening, fraction };
  });
  const fraction = measurements.reduce((total, item) => total + item.fraction, 0) / measurements.length;
  const phase = fraction > 0.68 ? "张开" : fraction < 0.28 ? "闭合" : "过渡";
  const action = state.episode.signals.find((signal) =>
    signal.dimension_labels?.includes("gripper_command"));
  let command = "";
  if (action) {
    const dimension = action.dimension_labels.indexOf("gripper_command");
    const sample = sampleIndex(action, state.frame);
    const value = Number(action.values[sample]?.[dimension] || 0);
    command = ` · 命令 ${value > 0.2 ? "闭合" : value < -0.2 ? "张开" : "保持"}`;
  }
  const values = measurements.map(({ track, opening }) => {
    const side = track.role.startsWith("left_") ? "左 " : track.role.startsWith("right_") ? "右 " : "";
    const value = track.gripper_opening_unit === "normalized"
      ? `${(opening * 100).toFixed(0)}%`
      : `${(opening * 1000).toFixed(1)} mm`;
    const inferred = ["range_normalized", "structure_inferred"].includes(track.gripper_opening_quality)
      ? "（推断）" : "";
    return `${side}${value}${inferred}`;
  }).join(" · ");
  elements.sceneGripperState.hidden = false;
  elements.sceneGripperState.textContent = `夹爪 ${phase} · ${values}${command}`;
}

function cameraStride() {
  if (!state.episode) return 1;
  return Math.max(1, Math.round(state.episode.fps / 12));
}

function updateCameraFrames(nonNativeOnly = false) {
  document.querySelectorAll(".camera-feed").forEach((figure) => {
    if (nonNativeOnly && figure.querySelector("video") && figure.dataset.nativeError !== "true") return;
    figure.dataset.targetFrame = String(state.frame);
    requestCameraFrame(figure);
  });
}

function requestCameraFrame(figure) {
  if (!figure.isConnected || figure.dataset.loading === "true") return;
  const frame = figure.dataset.targetFrame;
  if (figure.dataset.renderedFrame === frame) return;
  const params = new URLSearchParams({
    source: figure.dataset.source,
    episode: figure.dataset.episode,
    camera: figure.dataset.camera,
    frame,
  });
  figure.dataset.loading = "true";
  figure.dataset.requestedFrame = frame;
  figure.querySelector("img").src = `/api/frame?${params}`;
}

function completeCameraFrame(figure, succeeded) {
  figure.dataset.loading = "false";
  if (!figure.isConnected) return;
  if (succeeded) figure.dataset.renderedFrame = figure.dataset.requestedFrame;
  refreshCameraFrameLabel();
  if (figure.dataset.targetFrame !== figure.dataset.requestedFrame) requestCameraFrame(figure);
}

function refreshCameraFrameLabel() {
  const figures = [...document.querySelectorAll(".camera-feed")];
  if (!figures.length) {
    elements.cameraFrameLabel.textContent = "未选择相机";
    return;
  }
  if (state.playing && playableNativeVideos().length
      && !figures.some((figure) => figure.classList.contains("native-playing"))) {
    elements.cameraFrameLabel.textContent = `等待视频 · 帧 ${state.frame + 1}`;
    return;
  }
  if (state.playing && figures.some((figure) => figure.classList.contains("native-playing"))) {
    elements.cameraFrameLabel.textContent = `原生视频同步 · 帧 ${state.frame + 1}`;
    return;
  }
  const rendered = figures
    .map((figure) => Number(figure.dataset.renderedFrame))
    .filter(Number.isFinite);
  if (!rendered.length) {
    elements.cameraFrameLabel.textContent = `载入帧 ${state.frame + 1}`;
    return;
  }
  const first = Math.min(...rendered);
  const last = Math.max(...rendered);
  if (first === state.frame && last === state.frame) {
    elements.cameraFrameLabel.textContent = `同步帧 ${state.frame + 1}`;
  } else {
    const displayed = first === last ? `${first + 1}` : `${first + 1}–${last + 1}`;
    elements.cameraFrameLabel.textContent = `画面帧 ${displayed} · 目标 ${state.frame + 1}`;
  }
}

function renderPlanes() {
  const active = state.episode.trajectories.filter(trackIsVisible);
  const groups = groupComparableTracks(active);
  elements.planeLabel.textContent = planeTitle(state.plane);
  elements.planeGrid.replaceChildren(...groups.map((group, index) => createPlaneCard(group, index)));
  if (!groups.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "选择位置轨迹后生成独立坐标面";
    elements.planeGrid.append(empty);
  }
}

function groupComparableTracks(tracks) {
  const groups = new Map();
  tracks.forEach((track) => {
    const key = track.comparison_group || track.id;
    if (!groups.has(key)) groups.set(key, { id: key, tracks: [] });
    groups.get(key).tracks.push(track);
  });
  return [...groups.values()].map((group) => ({
    ...group,
    tracks: group.tracks.sort((left, right) =>
      (left.source_type === "state" ? 0 : 1) - (right.source_type === "state" ? 0 : 1)),
  }));
}

function planeGroupLabel(group) {
  const stateTrack = group.tracks.find((track) => track.source_type === "state");
  const primary = stateTrack || group.tracks[0];
  if (primary?.category === "eef") return primary.role === "eef" ? "末端 / 夹爪中心" : primary.label;
  if (primary?.category === "gripper") return "夹爪";
  if (group.id === "navigation-path") return "任务路径";
  return primary?.label || group.id;
}

function createPlaneCard(group, colorIndex) {
  const article = document.createElement("article");
  article.className = "plane-card";
  article.dataset.group = group.id;
  const header = document.createElement("header");
  const primary = group.tracks[0];
  const color = TRACK_CATEGORY_COLORS[primary.category] || SERIES_COLORS[colorIndex % SERIES_COLORS.length];
  header.innerHTML = `<div><span class="track-swatch" style="background:${color}"></span><b>${escapeHtml(planeGroupLabel(group))}</b></div><div class="plane-legend">${group.tracks.map((track) => `<span class="${track.source_type}"><i style="--track-color:${color}"></i>${escapeHtml(TRACK_SOURCE_LABELS[track.source_type] || track.source_type)}</span>`).join("")}</div><small>${escapeHtml(planeTitle(state.plane))}</small>`;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 420 210");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `${planeGroupLabel(group)}状态与动作目标 ${planeTitle(state.plane)} 轨迹`);
  const coordinates = group.tracks.map((track) => ({ track, coords: planeCoordinates(track) }));
  const extent = coordinateExtent(coordinates.flatMap((item) => item.coords));
  const series = coordinates.map(({ track, coords }) => ({
    track,
    points: coords.map(([a, b]) => [
      project(a, extent.minA, extent.maxA, 28, 402),
      project(b, extent.minB, extent.maxB, 190, 18),
    ]),
  }));
  svg.innerHTML = `
    <line class="plane-axis" x1="28" y1="190" x2="402" y2="190"></line>
    <line class="plane-axis" x1="28" y1="18" x2="28" y2="190"></line>
    ${series.map(({ track, points }) => {
      const encoded = points.map((point) => point.join(",")).join(" ");
      const start = points[0] || [28, 190];
      return `<g data-track="${escapeHtml(track.id)}" class="plane-series source-${track.source_type}">
        <polyline class="plane-path-muted" points="${encoded}"></polyline>
        <polyline class="plane-path-progress" data-progress points="${encoded}" style="stroke:${color}"></polyline>
        <circle class="plane-start" cx="${start[0]}" cy="${start[1]}" r="3"></circle>
        <circle class="plane-marker" data-marker r="${track.source_type === "action" ? 4 : 5}" style="fill:${color}"></circle>
      </g>`;
    }).join("")}
    <text x="402" y="205" text-anchor="end">${state.plane[0].toUpperCase()}</text>
    <text x="15" y="18">${state.plane[1].toUpperCase()}</text>`;
  svg.dataset.series = JSON.stringify(Object.fromEntries(
    series.map(({ track, points }) => [track.id, points])));
  article.append(header, svg);
  return article;
}

function updatePlaneMarkers() {
  document.querySelectorAll(".plane-card").forEach((card) => {
    const svg = card.querySelector("svg");
    const series = JSON.parse(svg.dataset.series || "{}");
    svg.querySelectorAll("[data-track]").forEach((trackGroup) => {
      const track = state.episode.trajectories.find((item) => item.id === trackGroup.dataset.track);
      const points = series[trackGroup.dataset.track] || [];
      if (!track || !points.length) return;
      const index = sampleIndex(track, state.frame);
      const [x, y] = points[index] || points.at(-1);
      const marker = trackGroup.querySelector("[data-marker]");
      marker.setAttribute("cx", x);
      marker.setAttribute("cy", y);
      const progress = trackGroup.querySelector("[data-progress]");
      progress.setAttribute("points", points.slice(0, index + 1).map((point) => point.join(",")).join(" "));
    });
  });
}

function renderSignals() {
  const dimensions = buildSignalDimensions(state.episode.signals);
  elements.signalCount.textContent = `${dimensions.length} 个维度`;
  elements.signalGrid.replaceChildren(...dimensions.map((dimension) => {
    const article = document.createElement("article");
    article.className = "signal-card";
    const heading = document.createElement("header");
    const schema = dimension.series.map((series) => series.label).join(" / ");
    heading.innerHTML = `
      <div class="dimension-title"><b>${escapeHtml(dimension.label)}</b><small>${escapeHtml(schema)}</small></div>
      <div class="signal-legend">${dimension.series.map((series) => `
        <span class="${series.kind}"><i style="--series-color:${series.color}"></i>${escapeHtml(series.legend)}</span>`).join("")}</div>`;
    const canvas = document.createElement("canvas");
    canvas.width = 640;
    canvas.height = 220;
    canvas._dimension = dimension;
    canvas.setAttribute("aria-label", `${dimension.label} 状态与动作时序图`);
    const ranges = document.createElement("footer");
    ranges.className = "signal-ranges";
    ranges.innerHTML = dimension.series.map((series) => {
      const [minimum, maximum] = numericExtent(series.values);
      return `<span style="--series-color:${series.color}">${escapeHtml(series.legend)} ${formatSignalValue(minimum)}…${formatSignalValue(maximum)}</span>`;
    }).join("");
    const diagnostics = signalDiagnostics(dimension);
    const diagnosticRow = document.createElement("div");
    diagnosticRow.className = "signal-diagnostics";
    diagnosticRow.hidden = diagnostics === null;
    if (diagnostics?.discrete) {
      diagnosticRow.innerHTML = "<span>离散开合命令 · 不使用连续跟踪增益诊断</span>";
    } else if (diagnostics) {
      diagnosticRow.innerHTML = `<span>相关性 <b>${formatMetric(diagnostics.correlation)}</b></span><span>单步增益 <b>${formatMetric(diagnostics.gain)}</b></span><span>响应延迟 <b>${diagnostics.lag} 帧</b></span>`;
    }
    article.append(heading, canvas, diagnosticRow, ranges);
    requestAnimationFrame(() => drawDimensionSignal(canvas, dimension));
    return article;
  }));
}

function signalDiagnostics(dimension) {
  const response = dimension.series.find((series) => series.kind === "response");
  const action = dimension.series.find((series) => series.kind === "action");
  if (!response || !action || response.values.length < 3 || action.values.length < 3) return null;
  if (dimension.series.some((series) => series.label.includes("gripper"))) {
    return { discrete: true };
  }
  const count = Math.min(response.values.length, action.values.length);
  let best = null;
  for (let lag = 0; lag <= Math.min(5, count - 2); lag += 1) {
    const commands = action.values.slice(0, count - lag);
    const observed = response.values.slice(lag, count);
    const correlation = pearsonCorrelation(commands, observed);
    if (!Number.isFinite(correlation)) continue;
    if (!best || correlation > best.correlation) best = { lag, correlation };
  }
  if (!best) return null;
  const commands = action.values.slice(0, count - best.lag);
  const observed = response.values.slice(best.lag, count);
  const denominator = commands.reduce((total, value) => total + value * value, 0);
  const numerator = commands.reduce((total, value, index) => total + value * observed[index], 0);
  return { ...best, gain: denominator > 1e-12 ? numerator / denominator : 0 };
}

function pearsonCorrelation(left, right) {
  const count = Math.min(left.length, right.length);
  if (count < 2) return Number.NaN;
  const leftMean = left.slice(0, count).reduce((total, value) => total + value, 0) / count;
  const rightMean = right.slice(0, count).reduce((total, value) => total + value, 0) / count;
  let covariance = 0;
  let leftVariance = 0;
  let rightVariance = 0;
  for (let index = 0; index < count; index += 1) {
    const leftDelta = left[index] - leftMean;
    const rightDelta = right[index] - rightMean;
    covariance += leftDelta * rightDelta;
    leftVariance += leftDelta * leftDelta;
    rightVariance += rightDelta * rightDelta;
  }
  const denominator = Math.sqrt(leftVariance * rightVariance);
  return denominator > 1e-12 ? covariance / denominator : Number.NaN;
}

function formatMetric(value) {
  return Number.isFinite(value) ? value.toFixed(2) : "-";
}

function buildSignalDimensions(signals) {
  const typed = signals.map((signal) => ({ signal, kind: signalKind(signal) }));
  const responseSignal = typed.find((item) => item.kind === "response");
  const stateSignal = responseSignal || typed.find((item) => item.kind === "state");
  const actionSignal = typed.find((item) => item.kind === "action");
  const consumed = new Set();
  const dimensions = [];

  if (stateSignal && actionSignal) {
    consumed.add(stateSignal.signal.id);
    consumed.add(actionSignal.signal.id);
    const stateWidth = stateSignal.signal.values[0]?.length || 0;
    const actionWidth = actionSignal.signal.values[0]?.length || 0;
    for (let index = 0; index < Math.max(stateWidth, actionWidth); index += 1) {
      const series = [];
      if (index < stateWidth) series.push(dimensionSeries(stateSignal.signal, index, stateSignal.kind));
      if (index < actionWidth) series.push(dimensionSeries(actionSignal.signal, index, "action"));
      dimensions.push(makeDimension(series, index));
    }
    mergeGripperDimensions(dimensions);
    if (responseSignal) {
      typed.filter((item) => item.kind === "state").forEach((item) => consumed.add(item.signal.id));
    }
  }

  typed.filter((item) => !consumed.has(item.signal.id)).forEach(({ signal, kind }) => {
    const width = signal.values[0]?.length || 0;
    for (let index = 0; index < width; index += 1) {
      dimensions.push(makeDimension([dimensionSeries(signal, index, kind)], index));
    }
  });
  return dimensions;
}

function signalKind(signal) {
  const text = `${signal.key} ${signal.label}`.toLowerCase();
  if (text.includes("observed_response") || text.includes("状态响应")) return "response";
  if (text.includes("action") || text.includes("control") || text.includes("command")) return "action";
  if (text.includes("state") || text.includes("joint") || text.includes("qpos") || text.includes("proprio")) return "state";
  return "signal";
}

function dimensionSeries(signal, dimension, kind) {
  const label = signal.dimension_labels[dimension] || `d${dimension}`;
  const displayLabel = signal.dimension_display_labels?.[dimension] || label;
  const sameKindIndex = ["state", "response"].includes(kind) && label.includes("right_") ? 1 : 0;
  const colors = {
    state: ["#63c6b5", "#79aef2", "#c394e8"],
    response: ["#63c6b5", "#79aef2", "#c394e8"],
    action: ["#f1a35e", "#e07162"],
    signal: SERIES_COLORS,
  };
  return {
    kind,
    label,
    displayLabel,
    values: signal.values.map((row) => Number(row[dimension] || 0)),
    frameIndices: signal.frame_indices,
    color: colors[kind][sameKindIndex % colors[kind].length],
    legend: signalLegend(kind, label),
  };
}

function signalLegend(kind, label) {
  if (kind === "action") return "动作命令";
  if (kind === "response") return "状态响应";
  if (kind === "state" && label.includes("left_")) return "左状态";
  if (kind === "state" && label.includes("right_")) return "右状态";
  return kind === "state" ? "状态" : "信号";
}

function makeDimension(series, index) {
  const displayLabels = [...new Set(series.map((item) => item.displayLabel).filter(Boolean))];
  return {
    id: `dimension-${index}-${series.map((item) => item.label).join("-")}`,
    label: displayLabels.length ? displayLabels.join(" / ") : dimensionDisplayName(series.map((item) => item.label), index),
    series,
  };
}

function mergeGripperDimensions(dimensions) {
  const matches = dimensions
    .map((dimension, index) => ({ dimension, index }))
    .filter(({ dimension }) => dimension.series.some((series) => series.label.includes("gripper")));
  if (matches.length < 2) return;
  const merged = {
    id: "dimension-gripper",
    label: "夹爪",
    series: matches.flatMap(({ dimension }) => dimension.series),
  };
  dimensions.splice(matches[0].index, 1, merged);
  for (let index = matches.length - 1; index >= 1; index -= 1) {
    dimensions.splice(matches[index].index, 1);
  }
}

function dimensionDisplayName(labels, index) {
  const text = labels.join(" ").toLowerCase();
  if (text.includes("gripper")) return "夹爪";
  const axis = ["x", "y", "z"].find((value) =>
    text.includes(`_${value}`) || text === value || text.includes(`t${value}`));
  if (text.includes("axis_angle") || text.includes("rotation") || text.includes("rot_")) {
    return axis ? `轴角 ${axis.toUpperCase()}` : "旋转";
  }
  if (text.includes("qx") || text.includes("qy") || text.includes("qz") || text.includes("qw")) {
    const component = ["x", "y", "z", "w"].find((value) => text.includes(`q${value}`));
    return `四元数 ${component?.toUpperCase() || ""}`.trim();
  }
  if (text.includes("yaw")) return "偏航角";
  if (axis && (text.includes("eef_") || text.includes("delta_") || text.includes(`t${axis}`))) {
    return `${axis.toUpperCase()} 平移`;
  }
  const joint = labels.find((label) => /^(j|q)\d+$/i.test(label));
  if (joint) return `关节 ${joint.toUpperCase()}`;
  const useful = labels.find((label) => !/^d\d+$/.test(label));
  return useful || `维度 ${index + 1}`;
}

function drawDimensionSignal(canvas, dimension) {
  const base = document.createElement("canvas");
  base.width = canvas.width;
  base.height = canvas.height;
  const context = base.getContext("2d");
  const width = base.width;
  const height = base.height;
  context.clearRect(0, 0, width, height);
  const style = getComputedStyle(document.documentElement);
  context.strokeStyle = style.getPropertyValue("--line-strong").trim();
  context.globalAlpha = 0.45;
  context.lineWidth = 1;
  for (let line = 1; line < 4; line += 1) {
    const y = (height * line) / 4;
    context.beginPath(); context.moveTo(18, y); context.lineTo(width - 18, y); context.stroke();
  }
  const comparableSeries = dimension.series.filter((series) => ["response", "action"].includes(series.kind));
  const sharedExtent = comparableSeries.length > 1
    ? numericExtent(comparableSeries.flatMap((series) => series.values))
    : null;
  const extents = Object.fromEntries([...new Set(dimension.series.map((series) => series.kind))].map((kind) => [
    kind,
    sharedExtent && ["response", "action"].includes(kind)
      ? sharedExtent
      : numericExtent(dimension.series.filter((series) => series.kind === kind).flatMap((series) => series.values)),
  ]));
  dimension.series.forEach((series) => {
    const [minimum, maximum] = extents[series.kind];
    context.strokeStyle = series.color;
    context.globalAlpha = 0.92;
    context.lineWidth = series.kind === "action" ? 2.3 : 2;
    context.setLineDash(series.kind === "action" ? [8, 5] : []);
    context.beginPath();
    series.values.forEach((value, index) => {
      const frame = series.frameIndices[index] ?? index;
      const x = project(frame, 0, Math.max(1, state.episode.frame_count - 1), 18, width - 18);
      const y = project(value, minimum, maximum, height - 18, 16);
      index ? context.lineTo(x, y) : context.moveTo(x, y);
    });
    context.stroke();
  });
  context.setLineDash([]);
  context.globalAlpha = 1;
  canvas._baseCanvas = base;
  drawSignalMarker(canvas);
}

function drawSignalMarker(canvas) {
  const context = canvas.getContext("2d");
  if (!canvas._baseCanvas) return;
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(canvas._baseCanvas, 0, 0);
  const x = project(state.frame, 0, Math.max(1, state.episode.frame_count - 1), 18, canvas.width - 18);
  context.strokeStyle = effectiveTheme() === "dark" ? "#ffffff" : "#17201f";
  context.globalAlpha = 0.72;
  context.lineWidth = 1.5;
  context.beginPath(); context.moveTo(x, 7); context.lineTo(x, canvas.height - 7); context.stroke();
  context.globalAlpha = 1;
}

function updateSignalMarkers() {
  document.querySelectorAll(".signal-card canvas").forEach((canvas) => drawSignalMarker(canvas));
}

function numericExtent(values) {
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  if (Math.abs(maximum - minimum) < 1e-12) return [minimum - 1, maximum + 1];
  return [minimum, maximum];
}

function formatSignalValue(value) {
  const absolute = Math.abs(value);
  if (absolute > 0 && (absolute < 0.001 || absolute >= 1000)) return value.toExponential(1);
  return value.toLocaleString("zh-CN", { maximumFractionDigits: 3 });
}

function renderFormatTable() {
  const episode = state.episode;
  elements.formatCameraSummary.textContent = `${episode.cameras.length} 个相机`;
  elements.formatTrackSummary.textContent = `${episode.trajectories.length} 条位置轨迹`;
  elements.formatSignalSummary.textContent = `${episode.signals.length} 组时序信号`;
  elements.formatTable.replaceChildren(...episode.raw_fields.map((field) => {
    const row = document.createElement("tr");
    row.innerHTML = `<td>${escapeHtml(field.key)}</td><td>${escapeHtml(field.shape.join(" × "))}</td><td>${escapeHtml(detectionLabel(field.detected_as))}</td><td>${escapeHtml(field.axis_labels.join(", ") || "自动")}</td>`;
    return row;
  }));
  if (!episode.raw_fields.length) {
    const row = document.createElement("tr");
    row.innerHTML = '<td colspan="4">演示数据已直接采用 Trajectory Studio 标准格式</td>';
    elements.formatTable.append(row);
  }
}

function startPlayback() {
  if (!state.episode) return;
  const crop = state.annotation?.crop || { start_frame: 0, end_frame: state.episode.frame_count - 1 };
  if (state.frame < crop.start_frame || state.frame >= crop.end_frame) updateFrame(crop.start_frame, true);
  state.playbackGeneration += 1;
  state.playing = true;
  state.nativeBuffering = false;
  state.lastTick = performance.now();
  state.frameCarry = 0;
  elements.play.textContent = "Ⅱ";
  elements.play.setAttribute("aria-label", "暂停");
  syncNativeVideos(true);
}

function playbackEndFrame() {
  return state.annotation?.crop?.end_frame ?? Math.max(0, (state.episode?.frame_count || 1) - 1);
}

function stopPlayback(refreshFrame = true) {
  state.playbackGeneration += 1;
  state.playing = false;
  state.nativeBuffering = false;
  document.querySelectorAll(".camera-feed video").forEach((video) => video.pause());
  document.querySelectorAll(".camera-feed").forEach((figure) => figure.classList.remove("native-playing"));
  elements.play.textContent = "▶";
  elements.play.setAttribute("aria-label", "播放");
  if (refreshFrame) updateCameraFrames();
}

function nativeVideoTime(video) {
  return Number(video.dataset.startSeconds || 0)
    + state.frame / Math.max(state.episode?.fps || 1, 1e-6);
}

function playableNativeVideos() {
  return [...document.querySelectorAll(".camera-feed")].flatMap((figure) => {
    const video = figure.querySelector("video");
    return video && figure.dataset.nativeError !== "true" ? [{ figure, video }] : [];
  });
}

function observePresentedFrames(video) {
  if (typeof video.requestVideoFrameCallback !== "function") return;
  const observe = (_now, metadata) => {
    if (!video.isConnected) return;
    video.dataset.presentedMediaTime = String(metadata.mediaTime);
    video.requestVideoFrameCallback(observe);
  };
  video.requestVideoFrameCallback(observe);
}

function nativeVideoDataReady(video) {
  return video.dataset.blocked !== "true"
    && !video.seeking
    && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA;
}

function nativeVideoMediaTime(video) {
  const presented = Number(video.dataset.presentedMediaTime);
  if (state.speed <= 1 && Number.isFinite(presented)) return presented;
  return Number(video.currentTime || 0);
}

function nativeVideoLogicalTime(video) {
  return Math.max(0, nativeVideoMediaTime(video) - Number(video.dataset.startSeconds || 0));
}

function nativeVideosWithinDrift(entries) {
  if (entries.length < 2) return true;
  const times = entries.map(({ video }) => nativeVideoLogicalTime(video));
  const tolerance = 3 / Math.max(state.episode?.fps || 1, 1e-6);
  return Math.max(...times) - Math.min(...times) <= tolerance;
}

function holdNativeVideos(entries) {
  entries.forEach(({ figure, video }) => {
    figure.classList.remove("native-playing");
    if (!state.nativeBuffering) {
      video.pause();
      const target = nativeVideoTime(video);
      if (video.readyState > HTMLMediaElement.HAVE_NOTHING
          && Math.abs(video.currentTime - target) > 0.5 / Math.max(state.episode.fps, 1)) {
        video.currentTime = target;
      }
    }
  });
  state.nativeBuffering = true;
  state.lastTick = performance.now();
  state.frameCarry = 0;
  refreshCameraFrameLabel();
}

function syncNativeVideos(forceSeek = false) {
  if (!state.episode || !state.playing) return;
  const generation = state.playbackGeneration;
  playableNativeVideos().forEach(({ figure, video }) => {
    const target = nativeVideoTime(video);
    const tolerance = Math.max(0.045, 1 / Math.max(state.episode.fps, 1));
    if (video.readyState === HTMLMediaElement.HAVE_NOTHING) {
      video.load();
    } else if (forceSeek || !Number.isFinite(video.currentTime) || Math.abs(video.currentTime - target) > tolerance) {
      video.currentTime = target;
    }
    video.playbackRate = state.speed;
    if (video.paused && video.dataset.playPending !== "true") {
      video.dataset.playPending = "true";
      video.play().then(() => {
        video.dataset.playPending = "false";
        if (!state.playing || generation !== state.playbackGeneration) video.pause();
      }).catch((error) => {
        video.dataset.playPending = "false";
        figure.classList.remove("native-playing");
        if (error?.name !== "AbortError") figure.dataset.nativeError = "true";
      });
    }
  });
}

function animationLoop(now) {
  if (state.playing && state.episode) {
    const nativeVideos = playableNativeVideos();
    const nativeDataReady = nativeVideos.every(({ video }) => nativeVideoDataReady(video));
    const nativePlaybackReady = nativeDataReady
      && nativeVideos.every(({ video }) => !video.paused && video.dataset.playPending !== "true")
      && nativeVideosWithinDrift(nativeVideos);
    if (nativeVideos.length && !nativePlaybackReady) {
      if (!nativeDataReady || !nativeVideosWithinDrift(nativeVideos)) {
        holdNativeVideos(nativeVideos);
      } else {
        state.nativeBuffering = false;
        syncNativeVideos(false);
      }
    } else if (nativeVideos.length) {
      state.nativeBuffering = false;
      nativeVideos.forEach(({ figure }) => figure.classList.add("native-playing"));
      const logicalSeconds = nativeVideoLogicalTime(nativeVideos[0].video);
      const next = Math.floor(logicalSeconds * state.episode.fps + 1e-6);
      if (next >= playbackEndFrame()) {
        updateFrame(playbackEndFrame());
        stopPlayback();
      } else {
        if (next !== state.frame) updateFrame(next);
        syncNativeVideos(false);
      }
    } else {
      const delta = Math.min(0.1, Math.max(0, (now - state.lastTick) / 1000));
      state.lastTick = now;
      state.frameCarry += delta * state.episode.fps * state.speed;
      if (state.frameCarry >= 1) {
        const advance = Math.floor(state.frameCarry);
        state.frameCarry -= advance;
        const next = state.frame + advance;
        if (next >= playbackEndFrame()) {
          updateFrame(playbackEndFrame());
          stopPlayback();
        } else {
          updateFrame(next);
          syncNativeVideos(false);
        }
      }
    }
  }
  world?.render();
  requestAnimationFrame(animationLoop);
}

function bindEvents() {
  elements.source.addEventListener("change", async () => {
    try {
      if (!(await persistAnnotation())) {
        elements.source.value = state.sourceId;
        return;
      }
      await loadEpisodes();
    } catch (error) {
      showError(error.message);
    } finally {
      setLoading(false);
    }
  });
  elements.episode.addEventListener("change", async () => {
    if (!(await persistAnnotation())) {
      elements.episode.value = String(state.episodeIndex);
      return;
    }
    await loadEpisode();
  });
  elements.slider.addEventListener("input", () => { stopPlayback(false); updateFrame(Number(elements.slider.value), true); });
  elements.slider.addEventListener("change", () => updateCameraFrames());
  elements.previous.addEventListener("click", () => { stopPlayback(false); updateFrame(state.frame - 1, true); });
  elements.next.addEventListener("click", () => { stopPlayback(false); updateFrame(state.frame + 1, true); });
  elements.play.addEventListener("click", () => state.playing ? stopPlayback() : startPlayback());
  elements.speed.addEventListener("change", () => {
    state.speed = Number(elements.speed.value);
    document.querySelectorAll(".camera-feed video").forEach((video) => { video.playbackRate = state.speed; });
  });
  elements.planeSelect.addEventListener("change", () => { state.plane = elements.planeSelect.value; renderPlanes(); updatePlaneMarkers(); });
  document.querySelectorAll("[data-origin]").forEach((button) => button.addEventListener("click", () => {
    state.originMode = button.dataset.origin;
    document.querySelectorAll("[data-origin]").forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
    elements.sceneCoordinate.textContent = coordinateModeLabel();
    renderAxisLabels();
    world?.rebuildCoordinates();
    updateCameraCalibrationLabels();
    renderPlanes();
    updatePlaneMarkers();
  }));
  elements.fitScene.addEventListener("click", () => world?.fit());
  elements.formatButton.addEventListener("click", () => elements.formatDialog.showModal());
  elements.closeFormat.addEventListener("click", () => elements.formatDialog.close());
  elements.formatDialog.addEventListener("click", (event) => {
    if (event.target === elements.formatDialog) elements.formatDialog.close();
  });
  elements.theme.addEventListener("click", cycleTheme);
  elements.saveAnnotation.addEventListener("click", () => {
    state.annotationSaveBlocked = false;
    persistAnnotation();
  });
  elements.materialize.addEventListener("click", materializeAnnotation);
  elements.undo.addEventListener("click", undoAnnotation);
  elements.redo.addEventListener("click", redoAnnotation);
  elements.annotationTask.addEventListener("change", () => mutateAnnotation((document) => {
    document.task = elements.annotationTask.value;
  }));
  elements.cropIn.addEventListener("click", () => mutateAnnotation((document) => {
    document.crop.start_frame = Math.min(state.frame, document.crop.end_frame);
    constrainSegmentsToCrop(document);
  }));
  elements.cropOut.addEventListener("click", () => mutateAnnotation((document) => {
    document.crop.end_frame = Math.max(state.frame, document.crop.start_frame);
    constrainSegmentsToCrop(document);
  }));
  elements.cropReset.addEventListener("click", () => mutateAnnotation((document) => {
    document.crop = { start_frame: 0, end_frame: Math.max(0, state.episode.frame_count - 1) };
  }));
  elements.subtaskForm.addEventListener("submit", (event) => {
    event.preventDefault();
    addSubtask(elements.subtaskInput.value);
  });
  elements.addSegment.addEventListener("click", () => addSegment());
  elements.deleteSegment.addEventListener("click", deleteSelectedSegment);
  elements.annotationRuler.addEventListener("click", (event) => {
    seekAnnotationFrame(annotationFrameFromEvent(event, elements.annotationRuler));
  });
  elements.noteForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = elements.noteInput.value.trim();
    if (!text) return;
    mutateAnnotation((document) => document.notes.push({
      id: uniqueAnnotationId("note", document.notes),
      frame: state.frame,
      text,
    }));
    elements.noteInput.value = "";
  });
  elements.bboxDraw.addEventListener("click", () => {
    state.bboxDrawing = !state.bboxDrawing;
    renderBoxList();
  });
  document.querySelectorAll("[data-episode-outcome]").forEach((button) => {
    button.addEventListener("click", () => mutateAnnotation((document) => {
      document.tags.outcome = document.tags.outcome === button.dataset.episodeOutcome
        ? null : button.dataset.episodeOutcome;
    }));
  });
  document.querySelectorAll("[data-ordering]").forEach((button) => {
    button.addEventListener("click", () => mutateAnnotation((document) => {
      document.ordering = button.dataset.ordering;
    }));
  });
  document.querySelectorAll("[data-outcome-status]").forEach((button) => {
    button.addEventListener("click", () => {
      const selected = selectedOutcomeTarget();
      if (!selected) return;
      mutateAnnotation((document) => {
        const records = selected.isSegment ? document.segment_outcomes : document.subtask_records;
        const previous = records[selected.key]?.status;
        if (previous === button.dataset.outcomeStatus) {
          delete records[selected.key];
          return;
        }
        const record = records[selected.key] || {};
        record.status = button.dataset.outcomeStatus;
        record.failure_modes ||= [];
        if (record.status !== "execution_failure") record.failure_modes = [];
        if (record.status !== "skipped") record.goal_met_elsewhere = null;
        records[selected.key] = {
          ...record,
          source: "human",
        };
      });
    });
  });
  document.querySelectorAll("[data-failure-mode]").forEach((input) => {
    input.addEventListener("change", () => mutateSelectedOutcome((record) => {
      const modes = new Set(record.failure_modes || []);
      if (input.checked) modes.add(input.dataset.failureMode);
      else modes.delete(input.dataset.failureMode);
      record.failure_modes = [...modes];
    }));
  });
  elements.outcomePredicate.addEventListener("change", () => mutateSelectedOutcome((record) => {
    record.predicate = elements.outcomePredicate.value.trim() || null;
  }));
  elements.outcomeLesson.addEventListener("change", () => mutateSelectedOutcome((record) => {
    record.lesson = elements.outcomeLesson.value.trim() || null;
  }));
  elements.goalMetElsewhere.addEventListener("change", () => mutateSelectedOutcome((record) => {
    record.goal_met_elsewhere = elements.goalMetElsewhere.checked;
  }));
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyTheme);
  window.addEventListener("keydown", (event) => {
    const modifier = event.ctrlKey || event.metaKey;
    if (modifier && event.key.toLowerCase() === "s") {
      event.preventDefault();
      state.annotationSaveBlocked = false;
      persistAnnotation();
      return;
    }
    if (modifier && event.key.toLowerCase() === "z") {
      event.preventDefault();
      event.shiftKey ? redoAnnotation() : undoAnnotation();
      return;
    }
    if (modifier && event.key.toLowerCase() === "y") {
      event.preventDefault();
      redoAnnotation();
      return;
    }
    if (event.target.matches("input, textarea, select, button") || elements.formatDialog.open) return;
    if (event.code === "Space") { event.preventDefault(); state.playing ? stopPlayback() : startPlayback(); }
    if (event.code === "ArrowLeft") { stopPlayback(false); updateFrame(state.frame - 1, true); }
    if (event.code === "ArrowRight") { stopPlayback(false); updateFrame(state.frame + 1, true); }
    if (event.key.toLowerCase() === "i") elements.cropIn.click();
    if (event.key.toLowerCase() === "o") elements.cropOut.click();
    if (event.key.toLowerCase() === "n") addSegment();
    if ((event.key === "Delete" || event.key === "Backspace") && state.selectedSegmentId) deleteSelectedSegment();
  });
  window.addEventListener("beforeunload", () => {
    if (!state.annotationDirty || !state.annotation || !state.editable) return;
    fetch(`/api/annotation?${annotationParams()}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.annotation),
      keepalive: true,
    });
  });
}

function planeCoordinates(track) {
  const indices = state.plane === "xy" ? [0, 1] : state.plane === "xz" ? [0, 2] : [1, 2];
  return trackCoordinates(track).map((position) => [position[indices[0]], position[indices[1]]]);
}

function coordinateModeLabel() {
  if (state.originMode === "each") return "逐轨归零 · m";
  if (state.originMode === "source") return "数据源原始坐标 · 源单位";
  const qualities = {
    measured: "实测",
    hybrid_measured: "根位姿实测 / 足端模型",
    observed: "轨迹观测",
    support_assumed: "支撑面假设",
    local_estimate: "局部估计",
    axis_assumed: "轴向假设",
    motion_estimate: "运动估计",
    geometry_estimate: "几何估计",
    kinematic_estimate: "运动学估计",
    declared: "显式声明",
    model_derived: "模型确定",
    assumed: "单位假设",
    unavailable: "不可确定",
  };
  const frame = state.episode.support_frame;
  const quality = [
    `原点${qualities[frame.origin_quality] || frame.origin_quality}`,
    `根轨迹${qualities[frame.motion_quality] || frame.motion_quality}`,
    `朝向${qualities[frame.heading_quality] || frame.heading_quality}`,
    `尺度${qualities[frame.scale_quality] || frame.scale_quality}`,
  ].join(" · ");
  return `首帧支撑坐标 · ${frame.label} · ${quality} · FLU · m`;
}

function renderAxisLabels() {
  const labels = state.originMode === "source" ? ["X", "Y", "Z"] : ["X 前", "Y 左", "Z 上"];
  [elements.axisX, elements.axisY, elements.axisZ].forEach((element, index) => {
    element.textContent = labels[index];
  });
}

function trackCoordinates(track) {
  if (state.originMode === "source") return track.positions.map(supportToSource);
  if (state.originMode === "each") {
    const origin = semanticTrackOrigin(track, state.episode.trajectories);
    return track.positions.map((position) => subtract(position, origin));
  }
  return track.positions;
}

function articulationCoordinates(track, sample) {
  const points = track.articulation_points?.[sample] || [];
  if (state.originMode === "source") return points.map(supportToSource);
  if (state.originMode === "each") {
    const origin = semanticTrackOrigin(track, state.episode.trajectories);
    return points.map((position) => subtract(position, origin));
  }
  return points;
}

function cameraPositions(camera) {
  const positions = camera.calibration?.positions || [];
  if (state.originMode === "source") return positions.map(supportToSource);
  if (state.originMode === "each" && positions.length) {
    return positions.map((position) => subtract(position, positions[0]));
  }
  return positions;
}

function supportToSource(position) {
  const frame = state.episode.support_frame;
  return [0, 1, 2].map((sourceAxis) =>
    Number(frame.source_origin[sourceAxis] || 0)
    + [0, 1, 2].reduce(
      (value, robotAxis) => value
        + Number(position[robotAxis] || 0)
        * Number(frame.source_from_robot[sourceAxis][robotAxis] || 0),
      0,
    ) / Number(frame.meters_per_source_unit || 1));
}

function trackVectorCoordinates(vector) {
  return state.originMode === "source" ? supportVectorToSource(vector) : vector;
}

function cameraVectorCoordinates(vector) {
  return state.originMode === "source" ? supportVectorToSource(vector) : vector;
}

function supportVectorToSource(vector) {
  const basis = state.episode.support_frame.source_from_robot;
  return [0, 1, 2].map((sourceAxis) =>
    [0, 1, 2].reduce(
      (value, robotAxis) => value
        + Number(vector[robotAxis] || 0) * Number(basis[sourceAxis][robotAxis] || 0),
      0,
    ));
}

function semanticTrackOrigin(track, tracks) {
  const anchorCategory = track.category === "gripper" ? "eef" : track.category;
  const anchor = tracks.find((candidate) =>
    candidate.source_type === "state" && candidate.category === anchorCategory);
  return anchor ? vectorAt(anchor.positions, 0) : vectorAt(track.positions, 0);
}

function sampleIndex(channel, frame) {
  const indices = channel.frame_indices || [];
  if (!indices.length) return clamp(frame, 0, Math.max(0, (channel.positions || channel.values || []).length - 1));
  let low = 0;
  let high = indices.length - 1;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (indices[mid] <= frame) low = mid; else high = mid - 1;
  }
  return low;
}

function vectorAt(values, index) {
  const value = values?.[index] || [0, 0, 0];
  return [Number(value[0] || 0), Number(value[1] || 0), Number(value[2] || 0)];
}

function subtract(value, origin) {
  return [0, 1, 2].map((index) => Number(value[index] || 0) - Number(origin[index] || 0));
}

function midpoint(left, right) {
  return [0, 1, 2].map((index) => (Number(left[index] || 0) + Number(right[index] || 0)) / 2);
}

function worldPoint(value) {
  // Rear-view FLU: forward recedes, robot-left stays screen-left, and up stays vertical.
  return new THREE.Vector3(
    -Number(value[1] || 0),
    Number(value[2] || 0),
    -Number(value[0] || 0),
  );
}

function directionPoint(value) {
  return worldPoint(value);
}

function coordinateExtent(points) {
  const valuesA = points.map((point) => point[0]);
  const valuesB = points.map((point) => point[1]);
  let minA = Math.min(...valuesA, 0);
  let maxA = Math.max(...valuesA, 0);
  let minB = Math.min(...valuesB, 0);
  let maxB = Math.max(...valuesB, 0);
  const padA = Math.max((maxA - minA) * 0.08, 1e-4);
  const padB = Math.max((maxB - minB) * 0.08, 1e-4);
  return { minA: minA - padA, maxA: maxA + padA, minB: minB - padB, maxB: maxB + padB };
}

function project(value, min, max, outMin, outMax) {
  if (Math.abs(max - min) < 1e-12) return (outMin + outMax) / 2;
  return outMin + ((value - min) / (max - min)) * (outMax - outMin);
}

function option(value, label) {
  const node = document.createElement("option");
  node.value = value;
  node.textContent = label;
  return node;
}

function planeTitle(plane) {
  return `${plane[0].toUpperCase()} / ${plane[1].toUpperCase()}`;
}

function detectionLabel(value) {
  return ({ camera: "相机", trajectory: "位置轨迹", trajectory_set: "多点轨迹", signal: "时序信号" })[value] || value;
}

function trimText(value, length) {
  return value.length > length ? `${value.slice(0, length - 1)}…` : value;
}

function formatNumber(value) {
  return Number(value).toLocaleString("zh-CN", { maximumFractionDigits: 2 });
}

function numberFormat(value) {
  return Number(value).toLocaleString("zh-CN");
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char]);
}

function disposeObject(object) {
  object.traverse((child) => {
    child.geometry?.dispose?.();
    if (Array.isArray(child.material)) child.material.forEach((material) => material.dispose());
    else child.material?.dispose?.();
  });
}

function setLoading(visible, label = "载入轨迹") {
  elements.loading.classList.toggle("visible", visible);
  elements.loading.querySelector("b").textContent = label;
}

let toastTimer;
function showError(message) {
  clearTimeout(toastTimer);
  elements.toast.textContent = message;
  elements.toast.classList.add("show");
  toastTimer = setTimeout(() => elements.toast.classList.remove("show"), 7000);
}

function showMessage(message) {
  showError(message);
}

function effectiveTheme() {
  if (state.theme === "system") return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  return state.theme;
}

function applyTheme() {
  document.documentElement.dataset.theme = state.theme === "system" ? "" : state.theme;
  elements.theme.dataset.tip = `主题：${state.theme === "system" ? "跟随系统" : state.theme === "dark" ? "深色" : "浅色"}`;
  world?.applyTheme();
  if (state.episode) renderSignals();
}

function cycleTheme() {
  state.theme = state.theme === "system" ? "light" : state.theme === "light" ? "dark" : "system";
  localStorage.setItem("trajectory-studio-theme", state.theme);
  applyTheme();
}

bindEvents();
applyTheme();
requestAnimationFrame(animationLoop);
loadCatalog();
