import { useEffect, useMemo, useRef, useState } from "react";
import * as d3 from "d3";

export interface FCHeatmapProps {
  matrices: number[][][];
  title?: string;
}

export default function FCHeatmap({ matrices, title = "Dynamic FC Heatmap" }: FCHeatmapProps): JSX.Element {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [frameIndex, setFrameIndex] = useState(0);
  const matrix = useMemo(() => matrices[frameIndex] ?? matrices[0] ?? [], [frameIndex, matrices]);

  useEffect(() => {
    const svg = d3.select(svgRef.current);
    const width = 500;
    const height = 320;
    const n = matrix.length;
    svg.selectAll("*").remove();
    svg.attr("viewBox", `0 0 ${width} ${height}`);
    if (n === 0) {
      return;
    }
    const cell = Math.min(width, height) / n;
    const color = d3.scaleSequential(d3.interpolateTurbo).domain([-1, 1]);
    const rows = svg.append("g").attr("transform", "translate(8, 8)");
    rows
      .selectAll("g")
      .data(matrix)
      .join("g")
      .attr("transform", (_, rowIndex) => `translate(0, ${rowIndex * cell})`)
      .selectAll("rect")
      .data((row) => row)
      .join("rect")
      .attr("x", (_, columnIndex) => columnIndex * cell)
      .attr("width", cell)
      .attr("height", cell)
      .attr("rx", 2)
      .attr("fill", (value) => color(value));
  }, [matrix]);

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <h3>{title}</h3>
          <p className="panel-subtitle">D3-rendered connectivity states with time scrubbing at interaction speed.</p>
        </div>
        <div className="floating-card">
          Frame {frameIndex + 1} / {matrices.length}
        </div>
      </div>
      <div className="heatmap-shell">
        <svg ref={svgRef} width="100%" height="100%" />
      </div>
      <div className="range-row">
        <span className="helper-text">Scrub dynamic FC window</span>
        <input
          type="range"
          min={0}
          max={Math.max(matrices.length - 1, 0)}
          value={frameIndex}
          onChange={(event) => setFrameIndex(Number(event.target.value))}
        />
      </div>
    </div>
  );
}

