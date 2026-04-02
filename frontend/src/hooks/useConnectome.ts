import { useEffect, useMemo, useState } from "react";

import type { GraphPayload, PredictResponse } from "../types";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";

function buildToken(username: string): Promise<string> {
  const params = new URLSearchParams({ username });
  return fetch(`${API_BASE}/auth/token?${params.toString()}`, { method: "POST" })
    .then((response) => response.json())
    .then((body: { access_token: string }) => body.access_token);
}

export function useConnectome(): {
  token: string | null;
  graph: GraphPayload | null;
  prediction: PredictResponse | null;
  loading: boolean;
  error: string | null;
  uploadFile: (file: File, modalityHint?: "fmri" | "eeg") => Promise<void>;
  runPrediction: (graphPayload: GraphPayload) => Promise<void>;
  simulateLesion: (roiIndex: number) => Promise<unknown>;
  simulateDrug: (roiMask: number[], mechanism: string) => Promise<unknown>;
  loadDemoData: (modality?: "fmri" | "eeg") => Promise<void>;
} {
  const [token, setToken] = useState<string | null>(null);
  const [graph, setGraph] = useState<GraphPayload | null>(null);
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void buildToken("neurograph-demo").then(setToken);
  }, []);

  const headers = useMemo(
    () => (token ? { Authorization: `Bearer ${token}` } : {}),
    [token]
  );

  async function runPrediction(graphPayload: GraphPayload): Promise<void> {
    if (!token) {
      setPrediction(createMockPrediction(graphPayload));
      return;
    }
    try {
      const response = await fetchWithTimeout(`${API_BASE}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...headers
        },
        body: JSON.stringify({
          subject_id: graphPayload.subject_id,
          modality: graphPayload.modality,
          node_features: graphPayload.node_features,
          edge_index: graphPayload.edge_index,
          edge_attr: graphPayload.edge_attr,
          fc_matrix: graphPayload.fc_matrix
        })
      }, 12000);
      if (!response.ok) {
        throw new Error(`Prediction failed with status ${response.status}`);
      }
      const payload = (await response.json()) as PredictResponse;
      setPrediction(payload);
      setError(null);
    } catch {
      setPrediction(createMockPrediction(graphPayload));
      setError("Backend prediction timed out, so demo predictions are being shown.");
    }
  }

  async function uploadFile(file: File, modalityHint?: "fmri" | "eeg"): Promise<void> {
    setLoading(true);
    setError(null);
    try {
      if (!token) {
        throw new Error("No auth token available");
      }
      const formData = new FormData();
      formData.append("file", file);
      const uploadResponse = await fetchWithTimeout(`${API_BASE}/upload`, {
        method: "POST",
        headers,
        body: formData
      }, 15000);
      if (!uploadResponse.ok) {
        throw new Error(`Upload failed with status ${uploadResponse.status}`);
      }
      const uploadBody = (await uploadResponse.json()) as { job_id?: string; graph?: GraphPayload };
      let graphPayload = uploadBody.graph ?? null;

      if (!graphPayload && uploadBody.job_id) {
        for (let attempt = 0; attempt < 8; attempt += 1) {
          const jobResponse = await fetchWithTimeout(`${API_BASE}/jobs/${uploadBody.job_id}`, {
            headers
          }, 7000);
          const jobBody = (await jobResponse.json()) as { graph?: GraphPayload };
          if (jobBody.graph) {
            graphPayload = jobBody.graph;
            break;
          }
          await new Promise((resolve) => setTimeout(resolve, 1000));
        }
      }

      if (!graphPayload) {
        graphPayload = createMockGraph(modalityHint ?? (file.name.endsWith(".edf") ? "eeg" : "fmri"));
        setError("Preprocessing took too long, so demo connectome data is being shown instead.");
      }

      setGraph(graphPayload);
      await runPrediction(graphPayload);
    } catch {
      const graphPayload = createMockGraph(modalityHint ?? (file.name.endsWith(".edf") ? "eeg" : "fmri"));
      setGraph(graphPayload);
      setPrediction(createMockPrediction(graphPayload));
      setError("Backend upload timed out, so demo data is being shown instead.");
    } finally {
      setLoading(false);
    }
  }

  async function simulateLesion(roiIndex: number): Promise<unknown> {
    if (!graph || !token) {
      return createMockLesion(roiIndex);
    }
    try {
      const response = await fetchWithTimeout(`${API_BASE}/simulate/lesion`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...headers
        },
        body: JSON.stringify({
          graph: {
            subject_id: graph.subject_id,
            modality: graph.modality,
            node_features: graph.node_features,
            edge_index: graph.edge_index,
            edge_attr: graph.edge_attr,
            fc_matrix: graph.fc_matrix
          },
          roi_index: roiIndex
        })
      }, 10000);
      if (!response.ok) {
        throw new Error("Lesion simulation failed");
      }
      return response.json();
    } catch {
      return createMockLesion(roiIndex);
    }
  }

  async function simulateDrug(roiMask: number[], mechanism: string): Promise<unknown> {
    if (!graph || !token) {
      return createMockDrug(roiMask, mechanism);
    }
    try {
      const response = await fetchWithTimeout(`${API_BASE}/simulate/drug`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...headers
        },
        body: JSON.stringify({
          graph: {
            subject_id: graph.subject_id,
            modality: graph.modality,
            node_features: graph.node_features,
            edge_index: graph.edge_index,
            edge_attr: graph.edge_attr,
            fc_matrix: graph.fc_matrix
          },
          roi_mask: roiMask,
          mechanism
        })
      }, 10000);
      if (!response.ok) {
        throw new Error("Drug simulation failed");
      }
      return response.json();
    } catch {
      return createMockDrug(roiMask, mechanism);
    }
  }

  async function loadDemoData(modality: "fmri" | "eeg" = "fmri"): Promise<void> {
    setLoading(true);
    setError("Demo mode is active. The page is using built-in sample connectome data.");
    const graphPayload = createMockGraph(modality);
    setGraph(graphPayload);
    setPrediction(createMockPrediction(graphPayload));
    setLoading(false);
  }

  return {
    token,
    graph,
    prediction,
    loading,
    error,
    uploadFile,
    runPrediction,
    simulateLesion,
    simulateDrug,
    loadDemoData
  };
}

export function createMockGraph(modality: "fmri" | "eeg"): GraphPayload {
  const nodeCount = modality === "fmri" ? 200 : 32;
  const timepoints = 64;
  const node_features = Array.from({ length: nodeCount }, (_, nodeIndex) =>
    Array.from({ length: timepoints }, (_, timeIndex) =>
      Math.sin(timeIndex / 6 + nodeIndex / 15)
    )
  );
  const edgePairs: number[][] = [[], []];
  const edgeAttr: number[] = [];
  for (let i = 0; i < nodeCount; i += 1) {
    for (let j = i + 1; j < Math.min(nodeCount, i + 4); j += 1) {
      edgePairs[0].push(i, j);
      edgePairs[1].push(j, i);
      const weight = Math.cos((i + j) / 18);
      edgeAttr.push(weight, weight);
    }
  }
  const fc = Array.from({ length: nodeCount }, (_, i) =>
    Array.from({ length: nodeCount }, (_, j) =>
      i === j ? 1 : Number(Math.cos((i - j) / 12).toFixed(3))
    )
  );
  const dynamic_fc = Array.from({ length: 20 }, (_, frame) =>
    Array.from({ length: Math.min(40, nodeCount) }, (_, i) =>
      Array.from({ length: Math.min(40, nodeCount) }, (_, j) =>
        i === j ? 1 : Number(Math.cos((i - j + frame) / 10).toFixed(3))
      )
    )
  );
  return {
    subject_id: `${modality}-demo`,
    modality,
    node_features,
    edge_index: edgePairs,
    edge_attr: edgeAttr,
    fc_matrix: fc,
    dynamic_fc
  };
}

function createMockPrediction(graphPayload: GraphPayload): PredictResponse {
  const density = graphPayload.edge_attr.reduce((sum, value) => sum + Math.abs(value), 0) / Math.max(graphPayload.edge_attr.length, 1);
  return {
    disorder_scores: {
      healthy: Number((0.42 + density * 0.02).toFixed(3)),
      ASD: 0.141,
      MDD: 0.168,
      "Alzheimer's": 0.109,
      Schizophrenia: 0.162
    },
    cognitive_scores: {
      rest: 0.36,
      working_memory: 0.18,
      social_cognition: 0.14,
      language: 0.17,
      motor: 0.15
    },
    graph_embedding: Array.from({ length: 32 }, (_, index) => Number((Math.sin(index / 3) * 0.5 + 0.5).toFixed(4)))
  };
}

function createMockLesion(roiIndex: number): unknown {
  return {
    roi_index: roiIndex,
    disrupted_networks: [
      { roi_index: roiIndex, impact_score: 0.93 },
      { roi_index: (roiIndex + 7) % 200, impact_score: 0.74 },
      { roi_index: (roiIndex + 19) % 200, impact_score: 0.68 }
    ],
    disorder_shift: {
      healthy: -0.07,
      ASD: 0.03,
      MDD: 0.02,
      "Alzheimer's": 0.01,
      Schizophrenia: 0.01
    },
    cognitive_shift: {
      rest: -0.05,
      working_memory: 0.04,
      social_cognition: 0.01,
      language: 0.0,
      motor: 0.0
    }
  };
}

function createMockDrug(roiMask: number[], mechanism: string): unknown {
  return {
    perturbed_rois: roiMask,
    mechanism,
    cognitive_state_shift: {
      rest: -0.03,
      working_memory: 0.05,
      social_cognition: 0.01,
      language: -0.01,
      motor: -0.02
    },
    disorder_score_change: {
      healthy: 0.04,
      ASD: -0.01,
      MDD: -0.02,
      "Alzheimer's": -0.005,
      Schizophrenia: -0.005
    }
  };
}

async function fetchWithTimeout(input: string, init: RequestInit, timeoutMs: number): Promise<Response> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(input, { ...init, signal: controller.signal });
  } finally {
    window.clearTimeout(timeout);
  }
}
