import { OrbitControls } from "@react-three/drei";
import { Canvas, ThreeEvent } from "@react-three/fiber";
import { useMemo, useState } from "react";
import { Color, DynamicDrawUsage, InstancedMesh, Matrix4, Object3D, Vector3 } from "three";
import { LineGeometry } from "three-stdlib";
import { LineMaterial } from "three-stdlib";
import { LineSegments2 } from "three-stdlib";
import mniCoords from "../../utils/mniCoords.json";
import type { ConnectomeGraph } from "../../hooks/useConnectome";

type ColoringMode = "network" | "disorder" | "attention";

type Props = {
  graph: ConnectomeGraph | null;
  threshold: number;
  coloringMode: ColoringMode;
  highlightedRoi: number | null;
  onSelectRoi: (roiIndex: number) => void;
};

type Coordinate = {
  id: number;
  x: number;
  y: number;
  z: number;
  network: string;
};

const NETWORK_COLORS: Record<string, string> = {
  default_mode: "#44d1ff",
  limbic: "#f97316",
  salience: "#facc15",
  dorsal_attention: "#7fffd4",
  ventral_attention: "#c084fc",
  somatomotor: "#fb7185",
  visual: "#60a5fa",
  frontoparietal: "#34d399",
  cerebellar: "#f472b6",
  subcortical: "#f59e0b"
};

function getColor(mode: ColoringMode, coordinate: Coordinate, isHighlighted: boolean) {
  if (isHighlighted) {
    return new Color("#ffffff");
  }
  if (mode === "network") {
    return new Color(NETWORK_COLORS[coordinate.network] ?? NETWORK_COLORS.default_mode);
  }
  if (mode === "disorder") {
    const intensity = ((coordinate.id % 10) + 1) / 10;
    return new Color(0.2 + intensity * 0.5, 0.15, 0.75 - intensity * 0.4);
  }
  const intensity = ((coordinate.id % 7) + 1) / 7;
  return new Color(0.15, 0.35 + intensity * 0.5, 0.95);
}

function WeightedEdges({ graph, threshold }: { graph: ConnectomeGraph; threshold: number }) {
  const segments = useMemo(() => {
    const coordinates = mniCoords as Coordinate[];
    const positions: number[] = [];
    const colors: number[] = [];
    graph.edge_attr.forEach((weight, index) => {
      const source = graph.edge_index[0][index];
      const target = graph.edge_index[1][index];
      if (Math.abs(weight) < threshold) {
        return;
      }
      const start = coordinates[source];
      const end = coordinates[target];
      if (!start || !end) {
        return;
      }
      positions.push(start.x, start.y, start.z, end.x, end.y, end.z);
      const normalized = Math.min(Math.abs(weight), 1);
      colors.push(normalized, 0.6 * (1 - normalized), 1 - normalized, normalized, 0.6 * (1 - normalized), 1 - normalized);
    });
    const geometry = new LineGeometry();
    geometry.setPositions(positions);
    geometry.setColors(colors);
    const material = new LineMaterial({
      linewidth: 0.0025,
      transparent: true,
      opacity: 0.55,
      vertexColors: true,
      resolution: new Vector3(window.innerWidth, window.innerHeight, 0)
    });
    const line = new LineSegments2(geometry, material);
    line.computeLineDistances();
    return line;
  }, [graph, threshold]);

  return <primitive object={segments} />;
}

function ROIInstances({
  coloringMode,
  highlightedRoi,
  onSelectRoi
}: {
  coloringMode: ColoringMode;
  highlightedRoi: number | null;
  onSelectRoi: (roiIndex: number) => void;
}) {
  const coordinates = mniCoords as Coordinate[];
  const [mesh, setMesh] = useState<InstancedMesh | null>(null);
  const temp = useMemo(() => new Object3D(), []);

  useMemo(() => {
    if (!mesh) {
      return;
    }
    coordinates.forEach((coordinate, index) => {
      temp.position.set(coordinate.x / 20, coordinate.y / 20, coordinate.z / 20);
      temp.scale.setScalar(highlightedRoi === index ? 1.55 : 1.0);
      temp.updateMatrix();
      mesh.setMatrixAt(index, temp.matrix);
      mesh.setColorAt(index, getColor(coloringMode, coordinate, highlightedRoi === index));
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) {
      mesh.instanceColor.needsUpdate = true;
    }
  }, [mesh, temp, coordinates, coloringMode, highlightedRoi]);

  const handleClick = (event: ThreeEvent<MouseEvent>) => {
    if (typeof event.instanceId === "number") {
      onSelectRoi(event.instanceId);
    }
  };

  return (
    <instancedMesh
      ref={(value) => {
        if (value) {
          value.instanceMatrix.setUsage(DynamicDrawUsage);
          setMesh(value);
        }
      }}
      args={[undefined, undefined, coordinates.length]}
      onClick={handleClick}
    >
      <sphereGeometry args={[0.12, 18, 18]} />
      <meshStandardMaterial />
    </instancedMesh>
  );
}

function ROIDetails({ graph, highlightedRoi }: { graph: ConnectomeGraph | null; highlightedRoi: number | null }) {
  const coordinate = highlightedRoi === null ? null : (mniCoords as Coordinate[])[highlightedRoi];
  const topConnections = useMemo(() => {
    if (!graph || highlightedRoi === null) {
      return [];
    }
    return graph.edge_attr
      .map((weight, index) => ({ weight, source: graph.edge_index[0][index], target: graph.edge_index[1][index] }))
      .filter((edge) => edge.source === highlightedRoi || edge.target === highlightedRoi)
      .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
      .slice(0, 10);
  }, [graph, highlightedRoi]);

  const series = graph && highlightedRoi !== null ? graph.node_features[highlightedRoi] ?? [] : [];

  return (
    <div className="stat-card">
      <h3>ROI Inspection</h3>
      {coordinate ? (
        <>
          <p>
            ROI {coordinate.id} | {coordinate.network}
          </p>
          <svg viewBox="0 0 300 120" width="100%" height="120" role="img" aria-label="ROI time series">
            <polyline
              fill="none"
              stroke="#7fffd4"
              strokeWidth="2"
              points={series
                .map((value, index) => `${(index / Math.max(series.length - 1, 1)) * 300},${60 - value * 20}`)
                .join(" ")}
            />
          </svg>
          <ul>
            {topConnections.map((edge) => (
              <li key={`${edge.source}-${edge.target}`}>
                ROI {edge.source} ↔ ROI {edge.target}: {edge.weight.toFixed(3)}
              </li>
            ))}
          </ul>
        </>
      ) : (
        <p>Select an ROI to inspect its time series and top connections.</p>
      )}
    </div>
  );
}

export default function ConnectomeViewer({ graph, threshold, coloringMode, highlightedRoi, onSelectRoi }: Props) {
  return (
    <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr", gap: "1rem", height: "100%" }}>
      <div style={{ height: "100%", minHeight: 500 }}>
        <Canvas camera={{ position: [0, 0, 18], fov: 50 }}>
          <ambientLight intensity={0.8} />
          <directionalLight position={[5, 8, 6]} intensity={1.2} />
          {graph ? <WeightedEdges graph={graph} threshold={threshold} /> : null}
          <ROIInstances coloringMode={coloringMode} highlightedRoi={highlightedRoi} onSelectRoi={onSelectRoi} />
          <OrbitControls enablePan={false} />
        </Canvas>
      </div>
      <ROIDetails graph={graph} highlightedRoi={highlightedRoi} />
    </div>
  );
}
