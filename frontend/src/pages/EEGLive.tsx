import FCHeatmap from "../components/FCHeatmap";
import { useWebSocket } from "../hooks/useWebSocket";

const WS_URL =
  (import.meta.env.VITE_WS_BASE as string | undefined)?.replace(/^http/, "ws") ??
  "ws://localhost:8000/stream";

export default function EEGLive(): JSX.Element {
  const { connected, latestFrame, frames } = useWebSocket(WS_URL);
  const matrices = frames.slice(-30).map((frame) => frame.connectivity);

  return (
    <div className="eeg-grid">
      <div className="panel">
        <div className="panel-header">
          <div>
            <h2>Real-time EEG Mode</h2>
            <p className="panel-subtitle">10 Hz streaming graph updates for coherence tracking, anomaly detection, and rolling network surveillance.</p>
          </div>
        </div>
        <div className="live-banner">
          <span>{connected ? "WebSocket connected" : "Connecting to EEG stream..."}</span>
          <span className={latestFrame?.anomaly ? "anomaly" : ""}>
            {latestFrame?.anomaly ? `Anomaly detected (z=${latestFrame.z_score.toFixed(2)})` : "No anomaly flagged"}
          </span>
        </div>
      </div>
      <FCHeatmap matrices={matrices.length > 0 ? matrices : [[[1]]]} title="Rolling 30s EEG Connectivity" />
      <div className="stats-grid">
        <div className="stat-card">
          <h3>Current Z-score</h3>
          <p>{latestFrame?.z_score.toFixed(3) ?? "--"}</p>
        </div>
        <div className="stat-card">
          <h3>Frames Buffered</h3>
          <p>{frames.length}</p>
        </div>
      </div>
    </div>
  );
}

