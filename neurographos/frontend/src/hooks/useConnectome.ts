import { useEffect, useState } from "react";

export type GraphJSON = {
  subject_id: string;
  modality: string;
  num_nodes: number;
  x: number[][];
  edge_index: number[][];
  edge_attr: number[];
  adjacency: number[][];
  window_index?: number | null;
};

type PredictionResponse = {
  disorder_scores: Record<string, number>;
  cognitive_scores: Record<string, number>;
};

export function useConnectome() {
  const [graph, setGraph] = useState<GraphJSON | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [token, setToken] = useState<string>("");

  useEffect(() => {
    fetch("http://localhost:8000/auth/demo-token")
      .then((response) => response.json())
      .then((payload) => setToken(payload.access_token))
      .catch(() => setToken(""));
  }, []);

  async function upload(file: File, subjectId: string, modality: "fmri" | "eeg", tr = 2.0) {
    setLoading(true);
    const formData = new FormData();
    formData.append("file", file);
    formData.append("subject_id", subjectId);
    formData.append("modality", modality);
    formData.append("tr", String(tr));
    const response = await fetch("http://localhost:8000/upload", {
      method: "POST",
      headers: token ? { Authorization: `Bearer ${token}` } : {},
      body: formData
    });
    const payload = await response.json();
    setGraph(payload.graph);
    setLoading(false);
    return payload.graph as GraphJSON;
  }

  async function predict(inputGraph: GraphJSON) {
    setLoading(true);
    const response = await fetch("http://localhost:8000/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(token ? { Authorization: `Bearer ${token}` } : {})
      },
      body: JSON.stringify({ graph: inputGraph, modality: inputGraph.modality })
    });
    const payload = (await response.json()) as PredictionResponse;
    setPrediction(payload);
    setLoading(false);
    return payload;
  }

  async function simulateLesion(inputGraph: GraphJSON, roiIndex: number) {
    const response = await fetch("http://localhost:8000/simulate/lesion", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(token ? { Authorization: `Bearer ${token}` } : {})
      },
      body: JSON.stringify({ graph: inputGraph, roi_index: roiIndex, modality: inputGraph.modality })
    });
    return response.json();
  }

  async function simulateDrug(inputGraph: GraphJSON, roiMask: boolean[], mechanism: string) {
    const response = await fetch("http://localhost:8000/simulate/drug", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(token ? { Authorization: `Bearer ${token}` } : {})
      },
      body: JSON.stringify({ graph: inputGraph, roi_mask: roiMask, mechanism, modality: inputGraph.modality })
    });
    return response.json();
  }

  return { graph, prediction, loading, upload, predict, simulateLesion, simulateDrug };
}
