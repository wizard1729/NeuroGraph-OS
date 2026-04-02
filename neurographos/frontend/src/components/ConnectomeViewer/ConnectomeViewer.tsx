import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import { Color, DynamicDrawUsage, Float32BufferAttribute, InstancedMesh, Matrix4, MeshBasicMaterial, Object3D, Vector3 } from "three";
import { LineMaterial, LineSegments2, LineSegmentsGeometry } from "three-stdlib";
import mniCoords from "../../utils/mniCoords.json";
import type { GraphJSON } from "../../hooks/useConnectome";

type Props = {
  graph: GraphJSON | null;
  colorMode: "network" | "salience" | "attention";
  threshold: number;
  onSelectRoi: (roiIndex: number) => void;
};

function ROIInstances({ graph, colorMode, onSelectRoi }: { graph: GraphJSON; colorMode: Props["colorMode"]; onSelectRoi: Props["onSelectRoi"] }) {
  const meshRef = useRef<InstancedMesh>(null);
  const dummy = useMemo(() => new Object3D(), []);
  const color = useMemo(() => new Color(), []);

  useEffect(() => {
    if (!meshRef.current) {
      return;
    }
    graph.x.forEach((_, index) => {
      const coord = mniCoords[index] ?? { x: 0, y: 0, z: 0, network: "default" };
      dummy.position.set(coord.x / 55, coord.y / 55, coord.z / 55);
      dummy.updateMatrix();
      meshRef.current?.setMatrixAt(index, dummy.matrix);
      if (colorMode === "network") {
        color.setHSL((index % 7) / 7, 0.75, 0.56);
      } else if (colorMode === "salience") {
        color.setRGB(1, Math.max(0.2, 1 - index / graph.num_nodes), 0.35);
      } else {
        color.setRGB(0.3, 0.8, Math.min(1, index / graph.num_nodes + 0.2));
      }
      meshRef.current?.setColorAt(index, color);
    });
    meshRef.current.instanceMatrix.needsUpdate = true;
  }, [colorMode, color, dummy, graph]);

  useFrame(({ clock }) => {
    if (meshRef.current) {
      meshRef.current.rotation.y = clock.elapsedTime * 0.08;
    }
  });

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, graph.num_nodes]} onClick={(event) => onSelectRoi(event.instanceId ?? 0)}>
      <sphereGeometry args={[0.08, 14, 14]} />
      <meshBasicMaterial />
    </instancedMesh>
  );
}

function ConnectomeEdges({ graph, threshold }: { graph: GraphJSON; threshold: number }) {
  const objectRef = useRef<LineSegments2 | null>(null);

  const lineObject = useMemo(() => {
    const positions: number[] = [];
    graph.edge_attr.forEach((weight, idx) => {
      if (Math.abs(weight) < threshold) {
        return;
      }
      const source = graph.edge_index[0][idx];
      const target = graph.edge_index[1][idx];
      const a = mniCoords[source];
      const b = mniCoords[target];
      if (!a || !b) {
        return;
      }
      positions.push(a.x / 55, a.y / 55, a.z / 55, b.x / 55, b.y / 55, b.z / 55);
    });
    const geometry = new LineSegmentsGeometry();
    geometry.setPositions(positions);
    const material = new LineMaterial({ color: 0x5ed3c1, linewidth: 0.0025, transparent: true, opacity: 0.38 });
    material.resolution.set(window.innerWidth, 540);
    const line = new LineSegments2(geometry, material);
    line.computeLineDistances();
    return line;
  }, [graph, threshold]);

  useEffect(() => {
    objectRef.current = lineObject;
    return () => {
      lineObject.geometry.dispose();
      lineObject.material.dispose();
    };
  }, [lineObject]);

  return <primitive object={lineObject} />;
}

export function ConnectomeViewer({ graph, colorMode, threshold, onSelectRoi }: Props) {
  const [selectedRoi, setSelectedRoi] = useState<number | null>(null);

  if (!graph) {
    return <div className="panel-card viewer-wrap">Upload a scan to render the connectome.</div>;
  }

  return (
    <div className="panel-card viewer-wrap">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <h3>3D Connectome Viewer</h3>
        <span>{selectedRoi !== null ? `ROI ${selectedRoi}` : "Select a node"}</span>
      </div>
      <Canvas camera={{ position: [0, 0, 7], fov: 55 }}>
        <ambientLight intensity={0.7} />
        <pointLight position={[4, 4, 4]} intensity={1.2} />
        <ROIInstances
          graph={graph}
          colorMode={colorMode}
          onSelectRoi={(roiIndex) => {
            setSelectedRoi(roiIndex);
            onSelectRoi(roiIndex);
          }}
        />
        <ConnectomeEdges graph={graph} threshold={threshold} />
        <OrbitControls enablePan enableZoom enableRotate />
      </Canvas>
    </div>
  );
}
