import * as d3 from "d3";
import { useEffect, useMemo, useRef } from "react";

type Props = {
  matrices: number[][][];
  currentIndex: number;
};

export function FCHeatmap({ matrices, currentIndex }: Props) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const matrix = useMemo(() => matrices[currentIndex] ?? matrices[0] ?? [], [matrices, currentIndex]);

  useEffect(() => {
    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();
    const size = 420;
    const cellSize = matrix.length > 0 ? size / matrix.length : size;
    const color = d3.scaleSequential(d3.interpolateRdBu).domain([1, -1]);
    svg.attr("viewBox", `0 0 ${size} ${size}`);
    matrix.forEach((row, i) => {
      row.forEach((value, j) => {
        svg
          .append("rect")
          .attr("x", j * cellSize)
          .attr("y", i * cellSize)
          .attr("width", cellSize)
          .attr("height", cellSize)
          .attr("fill", color(value))
          .attr("opacity", 0.92);
      });
    });
  }, [matrix]);

  return (
    <div className="panel-card">
      <h3>Dynamic FC Heatmap</h3>
      <svg ref={svgRef} style={{ width: "100%", aspectRatio: "1 / 1" }} />
    </div>
  );
}
