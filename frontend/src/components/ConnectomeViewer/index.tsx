import { useEffect, useMemo, useRef } from "react";
import { Canvas, extend, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";

import type { GraphPayload, RoiCoordinate } from "../../types";
import mniCoords from "../../utils/mniCoords.json";

extend({ Line2, LineGeometry, LineMaterial });

export interface ConnectomeViewerProps {
  graph: GraphPayload;
  colorMode: "network" | "salience" | "attention";
  threshold: number;
  selectedRoi: number | null;
  onSelectRoi: (roiId: number) => void;
}

function networkColor(network: string): string {
  const palette: Record<string, string> = {
    default_mode: "#84a8ff",
    salience: "#ff7f8d",
    dorsal_attention: "#49f0c1",
    visual: "#ffd166",
    somatomotor: "#c77dff",
    limbic: "#f77f00",
    frontoparietal: "#a7f432"
  };
  return palette[network] ?? "#d8f9ff";
}

function ROIInstances({
  rois,
  colorMode,
  selectedRoi,
  onSelectRoi
}: {
  rois: RoiCoordinate[];
  colorMode: "network" | "salience" | "attention";
  selectedRoi: number | null;
  onSelectRoi: (roiId: number) => void;
}): JSX.Element {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const tempObject = useMemo(() => new THREE.Object3D(), []);
  const tempColor = useMemo(() => new THREE.Color(), []);

  useEffect(() => {
    if (!meshRef.current) {
      return;
    }
    rois.forEach((roi, index) => {
      tempObject.position.set(roi.x / 50, roi.y / 50, roi.z / 50);
      tempObject.scale.setScalar(selectedRoi === roi.id ? 1.45 : 1);
      tempObject.updateMatrix();
      meshRef.current!.setMatrixAt(index, tempObject.matrix);
      const base = colorMode === "network" ? networkColor(roi.network) : colorMode === "salience" ? "#ff7f8d" : "#49f0c1";
      tempColor.set(base);
      meshRef.current!.setColorAt(index, tempColor);
    });
    meshRef.current.instanceMatrix.needsUpdate = true;
    if (meshRef.current.instanceColor) {
      meshRef.current.instanceColor.needsUpdate = true;
    }
  }, [colorMode, rois, selectedRoi, tempColor, tempObject]);

  return (
    <instancedMesh
      ref={meshRef}
      args={[undefined, undefined, rois.length]}
      onClick={(event) => {
        const instanceId = event.instanceId ?? 0;
        onSelectRoi(rois[instanceId].id);
      }}
    >
      <sphereGeometry args={[0.055, 18, 18]} />
      <meshStandardMaterial roughness={0.2} metalness={0.25} />
    </instancedMesh>
  );
}

function EdgeSegments({
  graph,
  rois,
  threshold,
  selectedRoi
}: {
  graph: GraphPayload;
  rois: RoiCoordinate[];
  threshold: number;
  selectedRoi: number | null;
}): JSX.Element {
  const { size } = useThree();
  const lineRef = useRef<Line2>(null);
  const positions = useMemo(() => {
    const output: number[] = [];
    const weights = graph.edge_attr.map((value) => Math.abs(value));
    const sorted = [...weights].sort((a, b) => a - b);
    const cutoff = sorted[Math.floor((1 - threshold) * Math.max(sorted.length - 1, 0))] ?? 0;
    for (let i = 0; i < graph.edge_attr.length; i += 1) {
      const source = graph.edge_index[0][i];
      const target = graph.edge_index[1][i];
      const weight = graph.edge_attr[i];
      if (Math.abs(weight) < cutoff) {
        continue;
      }
      if (selectedRoi !== null && source !== selectedRoi && target !== selectedRoi) {
        continue;
      }
      const a = rois[source];
      const b = rois[target];
      if (!a || !b) {
        continue;
      }
      output.push(a.x / 50, a.y / 50, a.z / 50, b.x / 50, b.y / 50, b.z / 50);
    }
    return output;
  }, [graph.edge_attr, graph.edge_index, rois, selectedRoi, threshold]);

  useEffect(() => {
    if (!lineRef.current) {
      return;
    }
    const geometry = new LineGeometry();
    geometry.setPositions(positions);
    lineRef.current.geometry = geometry;
    const material = lineRef.current.material as LineMaterial;
    material.resolution.set(size.width, size.height);
    material.linewidth = selectedRoi === null ? 0.0035 : 0.006;
    material.opacity = selectedRoi === null ? 0.22 : 0.8;
    material.needsUpdate = true;
  }, [positions, selectedRoi, size.height, size.width]);

  return (
    // @ts-expect-error three-stdlib types are narrower than the r3f extend helper.
    <line2 ref={lineRef}>
      {/* geometry/material are replaced imperatively to keep the viewer fast on threshold changes. */}
      {/* @ts-expect-error extended class */}
      <lineGeometry />
      {/* @ts-expect-error extended class */}
      <lineMaterial color={selectedRoi === null ? "#84a8ff" : "#49f0c1"} transparent />
    </line2>
  );
}

function CameraDrift(): null {
  const { camera } = useThree();
  useFrame(({ clock }) => {
    camera.position.x = Math.sin(clock.elapsedTime * 0.06) * 0.2;
  });
  return null;
}

export default function ConnectomeViewer({
  graph,
  colorMode,
  threshold,
  selectedRoi,
  onSelectRoi
}: ConnectomeViewerProps): JSX.Element {
  const rois = useMemo(() => (mniCoords as RoiCoordinate[]).slice(0, graph.node_features.length), [graph.node_features.length]);

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>3D Connectome Viewer</h3>
          <p className="panel-subtitle">Instanced ROI rendering with weighted line segments for high-density connectomes.</p>
        </div>
      </div>
      <div className="canvas-shell">
        <Canvas camera={{ position: [0, 0, 7], fov: 38 }}>
          <ambientLight intensity={0.8} />
          <pointLight position={[3, 4, 6]} intensity={18} />
          <ROIInstances rois={rois} colorMode={colorMode} selectedRoi={selectedRoi} onSelectRoi={onSelectRoi} />
          <EdgeSegments graph={graph} rois={rois} threshold={threshold} selectedRoi={selectedRoi} />
          <CameraDrift />
          <OrbitControls enablePan enableZoom enableRotate />
        </Canvas>
      </div>
    </div>
  );
}
