import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const container = document.getElementById("manipulationScene");

function worldPoint(value) {
  return new THREE.Vector3(
    -Number(value?.[1] || 0),
    Number(value?.[2] || 0),
    -Number(value?.[0] || 0),
  );
}

function finitePoint(value) {
  return Array.isArray(value)
    && value.length >= 3
    && value.slice(0, 3).every((item) => Number.isFinite(Number(item)));
}

function disposeObject(object) {
  object.traverse((child) => {
    child.geometry?.dispose?.();
    if (Array.isArray(child.material)) child.material.forEach((material) => material.dispose?.());
    else child.material?.dispose?.();
  });
}

class LiveManipulationScene {
  constructor(host) {
    this.host = host;
    this.data = new THREE.Group();
    this.lastEpisode = "";
    this.hasFit = false;
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor(0x090c0f, 1);
    this.renderer.domElement.id = "manipulationCanvas";
    this.renderer.domElement.setAttribute("aria-label", "Interactive 3D robot trajectory scene");
    host.append(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.add(this.data);
    this.camera = new THREE.PerspectiveCamera(44, 1, 0.005, 50);
    this.camera.up.set(0, 1, 0);
    this.camera.position.set(1.5, 1.25, 1.8);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.screenSpacePanning = true;
    this.controls.target.set(0, 0.5, 0);
    this.controls.minDistance = 0.08;
    this.controls.maxDistance = 20;

    const grid = new THREE.GridHelper(4, 40, 0x526b67, 0x253330);
    grid.material.transparent = true;
    grid.material.opacity = 0.42;
    this.scene.add(grid);
    this.scene.add(new THREE.AxesHelper(0.25));
    this.scene.add(new THREE.HemisphereLight(0xd9f4ee, 0x151a1c, 1.7));
    const key = new THREE.DirectionalLight(0xffffff, 1.4);
    key.position.set(2, 4, 3);
    this.scene.add(key);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(host);
    this.resize();
    this.animate();
  }

  clear() {
    while (this.data.children.length) {
      const child = this.data.children.pop();
      disposeObject(child);
    }
  }

  update(state) {
    const payload = state?.manipulation_scene;
    if (!payload || payload.schema_version !== "enactive_live_articulation_v1") return;
    this.clear();
    const points = (payload.articulation_points || []).filter(finitePoint).map(worldPoint);
    const segments = [];
    for (const edge of payload.articulation_edges || []) {
      const start = points[Number(edge?.[0])];
      const end = points[Number(edge?.[1])];
      if (start && end) segments.push(start, end);
    }
    if (segments.length) {
      const bones = new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(segments),
        new THREE.LineBasicMaterial({ color: 0xe4e9ec, transparent: true, opacity: 0.95 }),
      );
      this.data.add(bones);
    }
    if (points.length) {
      const issueJointIndices = new Set(
        (payload.joint_issues || [])
          .map((issue) => Number(issue?.joint_index))
          .filter((jointIndex) => Number.isInteger(jointIndex) && jointIndex >= 0),
      );
      const pointJointIndices = payload.articulation_joint_indices || [];
      const joints = new THREE.Points(
        new THREE.BufferGeometry().setFromPoints(points),
        new THREE.PointsMaterial({ color: 0x68b5f4, size: 6, sizeAttenuation: false }),
      );
      this.data.add(joints);
      const issuePoints = points.filter((_, index) => {
        const rawJointIndex = pointJointIndices[index];
        const jointIndex = Number(rawJointIndex);
        return rawJointIndex != null
          && Number.isInteger(jointIndex)
          && issueJointIndices.has(jointIndex);
      });
      if (issuePoints.length) {
        const issueMarkers = new THREE.Points(
          new THREE.BufferGeometry().setFromPoints(issuePoints),
          new THREE.PointsMaterial({
            color: 0xff5d5d,
            size: 8,
            sizeAttenuation: false,
            depthTest: false,
          }),
        );
        issueMarkers.renderOrder = 10;
        this.data.add(issueMarkers);
      }
    }

    const colors = [0x55d887, 0xe887aa, 0xf0b849, 0x79aef2];
    for (const [index, track] of (payload.end_effector_history || []).entries()) {
      const history = (track.positions || []).filter(finitePoint).map(worldPoint);
      if (!history.length) continue;
      const color = colors[index % colors.length];
      if (history.length > 1) {
        this.data.add(new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(history),
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.98 }),
        ));
      }
      const marker = new THREE.Mesh(
        new THREE.SphereGeometry(0.012, 16, 10),
        new THREE.MeshBasicMaterial({ color }),
      );
      marker.position.copy(history[history.length - 1]);
      this.data.add(marker);
    }

    const episode = String(state?.episode_id || "");
    if (!this.hasFit || episode !== this.lastEpisode) {
      this.fit();
      this.hasFit = true;
      this.lastEpisode = episode;
    }
  }

  fit() {
    const bounds = new THREE.Box3().setFromObject(this.data);
    if (bounds.isEmpty()) return;
    const center = bounds.getCenter(new THREE.Vector3());
    const size = bounds.getSize(new THREE.Vector3());
    const radius = Math.max(size.length() * 0.65, 0.35);
    const direction = new THREE.Vector3(1.25, 0.85, 1.35).normalize();
    this.camera.near = Math.max(radius / 300, 0.001);
    this.camera.far = Math.max(radius * 60, 20);
    this.camera.updateProjectionMatrix();
    this.camera.position.copy(center).addScaledVector(direction, radius * 2.4);
    this.controls.target.copy(center);
    this.controls.update();
  }

  resize() {
    const width = Math.max(1, this.host.clientWidth);
    const height = Math.max(1, this.host.clientHeight);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  animate() {
    requestAnimationFrame(() => this.animate());
    if (!this.host.hidden) {
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
    }
  }
}

let liveScene = null;
try {
  liveScene = new LiveManipulationScene(container);
  window.enactiveManipulationScene = {
    update: (state) => liveScene.update(state),
    resize: () => liveScene.resize(),
  };
  if (window.enactiveLatestDashboardState) liveScene.update(window.enactiveLatestDashboardState);
} catch (error) {
  container.dataset.error = "true";
  window.enactiveManipulationScene = null;
}
