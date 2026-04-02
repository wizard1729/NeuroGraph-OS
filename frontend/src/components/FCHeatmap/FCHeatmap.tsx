import * as d3 from "d3";
import { useEffect, useMemo, useRef, useState } from "react";

type Props = {
  matrices: number[][][];
  height?: number;
};

export default function FCHeatmap({ matrices, height = 360 }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [frame, setFrame] = useState(0);
  const activeMatrix = useMemo(() => matrices[Math.min(frame, Math.max(matrices.length - 1, 0))] ?? [], [frame, matrices]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !activeMatrix.length) {
      return;
    }
    const context = canvas.getContext("2d");
    if (!context) {
      return;
    }
    const size = activeMatrix.length;
    const width = canvas.clientWidth;
    canvas.width = width * devicePixelRatio;
    canvas.height = height * devicePixelRatio;
    context.scale(devicePixelRatio, devicePixelRatio);
    const cellSize = width / size;
    const color = d3.scaleSequential(d3.interpolateRdBu).domain([1, -1]);
    let animationFrame = 0;
    const draw = () => {
      context.clearRect(0, 0, width, height);
      activeMatrix.forEach((row, rowIndex) => {
        row.forEach((value, columnIndex) => {
          context.fillStyle = color(value);
          context.fillRect(columnIndex * cellSize, rowIndex * cellSize, cellSize, cellSize);
        });
      });
      animationFrame = requestAnimationFrame(draw);
    };
    animationFrame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(animationFrame);
  }, [activeMatrix, height]);

  return (
    <div>
      <div className="control-row">
        <label htmlFor="heatmap-frame">Time window</label>
        <input
          id="heatmap-frame"
          type="range"
          min={0}
          max={Math.max(matrices.length - 1, 0)}
          value={frame}
          onChange={(event) => setFrame(Number(event.target.value))}
        />
        <span>{frame + 1} / {Math.max(matrices.length, 1)}</span>
      </div>
      <canvas ref={canvasRef} style={{ width: "100%", height }} aria-label="Functional connectivity heatmap" />
    </div>
  );
}
