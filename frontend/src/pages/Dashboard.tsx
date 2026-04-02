import { useEffect, useMemo, useState } from "react";
import { useDropzone } from "react-dropzone";

import ConnectomeViewer from "../components/ConnectomeViewer";
import DisorderChart from "../components/DisorderChart";
import FCHeatmap from "../components/FCHeatmap";
import { useConnectome } from "../hooks/useConnectome";
import { generateClinicalReport } from "../utils/reportGenerator";
import type { GraphPayload } from "../types";

type ColorMode = "network" | "salience" | "attention";

function TimeSeriesPreview({
  graph,
  selectedRoi
}: {
  graph: GraphPayload;
  selectedRoi: number | null;
}): JSX.Element {
  const data = selectedRoi === null ? graph.node_features[0] : graph.node_features[selectedRoi];
  const points = data
    .map((value, index) => `${(index / Math.max(data.length - 1, 1)) * 100},${50 - value * 20}`)
    .join(" ");
  return (
    <div className="floating-card">
      <h4>ROI Time Series</h4>
      <svg viewBox="0 0 100 60" width="100%" height="120">
        <polyline fill="none" stroke="#49f0c1" strokeWidth="1.6" points={points} />
      </svg>
    </div>
  );
}

export default function Dashboard(): JSX.Element {
  const { graph, prediction, loading, error, uploadFile, simulateLesion, simulateDrug, loadDemoData } = useConnectome();
  const [selectedRoi, setSelectedRoi] = useState<number | null>(null);
  const [threshold, setThreshold] = useState(0.2);
  const [colorMode, setColorMode] = useState<ColorMode>("network");
  const [lesionResult, setLesionResult] = useState<unknown>(null);
  const [drugResult, setDrugResult] = useState<unknown>(null);
  const [drugClass, setDrugClass] = useState("increase dopamine in striatum");

  useEffect(() => {
    if (graph && selectedRoi === null && graph.node_features.length > 0) {
      setSelectedRoi(0);
    }
  }, [graph, selectedRoi]);

  const onDrop = async (acceptedFiles: File[]): Promise<void> => {
    if (acceptedFiles[0]) {
      await uploadFile(acceptedFiles[0]);
    }
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      "application/octet-stream": [".nii", ".nii.gz", ".edf"]
    },
    multiple: false
  });

  const topConnections = useMemo(() => {
    if (!graph || selectedRoi === null) {
      return [];
    }
    return graph.fc_matrix[selectedRoi]
      .map((weight, roiIndex) => ({ roiIndex, weight }))
      .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
      .slice(1, 11);
  }, [graph, selectedRoi]);

  return (
    <div className="dashboard-grid">
      <div className="panel">
        <div className="panel-header">
          <div>
            <h2>Clinical Dashboard</h2>
            <p className="panel-subtitle">Upload multimodal neuroimaging data to generate dynamic graphs and disease-aware predictions.</p>
          </div>
          <button
            onClick={() => {
              if (graph && prediction) {
                generateClinicalReport(graph, prediction, lesionResult, drugResult);
              }
            }}
            disabled={!graph || !prediction}
          >
            Export PDF Report
          </button>
        </div>

        <div {...getRootProps()} className="upload-zone">
          <input {...getInputProps()} />
          <div>
            <h3>{isDragActive ? "Release to process neurodata" : "Drop NIfTI or EDF here"}</h3>
            <p className="helper-text">
              {loading
                ? "Uploading, preprocessing, and inferring connectivity biomarkers..."
                : "Drag in HCP / ABIDE / ADNI / OpenNeuro-compatible files for auto-inference."}
            </p>
          </div>
        </div>

        <div className="button-row" style={{ marginTop: 16 }}>
          <button onClick={() => void loadDemoData("fmri")}>Load fMRI Demo</button>
          <button onClick={() => void loadDemoData("eeg")}>Load EEG Demo</button>
        </div>

        {error ? (
          <div className="floating-card" style={{ marginTop: 16 }}>
            <strong>Status</strong>
            <p className="helper-text">{error}</p>
          </div>
        ) : null}

        {graph ? (
          <>
            <div className="controls-grid" style={{ marginTop: 20 }}>
              <div className="floating-card">
                <h4>Viewer Controls</h4>
                <div className="range-row">
                  <label htmlFor="threshold-slider">Edge threshold</label>
                  <input
                    id="threshold-slider"
                    type="range"
                    min={0.05}
                    max={0.8}
                    step={0.05}
                    value={threshold}
                    onChange={(event) => setThreshold(Number(event.target.value))}
                  />
                  <span>{Math.round(threshold * 100)}%</span>
                </div>
                <div className="range-row">
                  <label htmlFor="color-mode">Color mode</label>
                  <select
                    id="color-mode"
                    value={colorMode}
                    onChange={(event) => setColorMode(event.target.value as ColorMode)}
                  >
                    <option value="network">Network membership</option>
                    <option value="salience">Disorder salience</option>
                    <option value="attention">Attention weight</option>
                  </select>
                </div>
              </div>
              <div className="floating-card">
                <h4>Simulation Controls</h4>
                <p className="helper-text">
                  Active ROI: {selectedRoi ?? "none"} {selectedRoi === null ? "(select a node in the viewer)" : ""}
                </p>
                <div className="button-row">
                  <button
                    onClick={async () => {
                      if (selectedRoi !== null) {
                        setLesionResult(await simulateLesion(selectedRoi));
                      }
                    }}
                    disabled={selectedRoi === null}
                  >
                    Run Lesion
                  </button>
                  <button
                    onClick={async () => {
                      if (selectedRoi !== null) {
                        setDrugResult(await simulateDrug([selectedRoi], drugClass));
                      }
                    }}
                    disabled={selectedRoi === null}
                  >
                    Simulate Drug
                  </button>
                </div>
                <select value={drugClass} onChange={(event) => setDrugClass(event.target.value)}>
                  <option value="increase dopamine in striatum">Increase dopamine in striatum</option>
                  <option value="decrease glutamate in limbic cortex">Decrease glutamate in limbic cortex</option>
                  <option value="increase serotonin in default mode network">Increase serotonin in default mode network</option>
                </select>
              </div>
            </div>

            <div style={{ marginTop: 20 }}>
              <ConnectomeViewer
                graph={graph}
                colorMode={colorMode}
                threshold={threshold}
                selectedRoi={selectedRoi}
                onSelectRoi={setSelectedRoi}
              />
            </div>
          </>
        ) : null}
      </div>

      <div className="eeg-grid">
        {prediction ? (
          <DisorderChart
            disorderScores={prediction.disorder_scores}
            cognitiveScores={prediction.cognitive_scores}
          />
        ) : null}

        {graph ? (
          <>
            <FCHeatmap matrices={graph.dynamic_fc ?? [graph.fc_matrix]} />
            <div className="panel">
              <div className="panel-header">
                <div>
                  <h3>ROI Drill-down</h3>
                  <p className="panel-subtitle">Click an ROI to inspect top-10 weighted connections and local activity dynamics.</p>
                </div>
              </div>
              <div className="roi-meta">
                <TimeSeriesPreview graph={graph} selectedRoi={selectedRoi} />
                <div className="floating-card">
                  <h4>Top-10 Connections</h4>
                  {topConnections.length === 0 ? (
                    <p className="helper-text">Select an ROI in the connectome viewer.</p>
                  ) : (
                    <ol>
                      {topConnections.map((connection) => (
                        <li key={connection.roiIndex}>
                          ROI {connection.roiIndex}: {connection.weight.toFixed(3)}
                        </li>
                      ))}
                    </ol>
                  )}
                </div>
              </div>
            </div>
            <div className="stats-grid">
              <div className="stat-card">
                <h3>Lesion Impact Panel</h3>
                <pre>{JSON.stringify(lesionResult, null, 2)}</pre>
              </div>
              <div className="stat-card">
                <h3>Drug Simulation Panel</h3>
                <pre>{JSON.stringify(drugResult, null, 2)}</pre>
              </div>
            </div>
          </>
        ) : null}
      </div>
    </div>
  );
}
