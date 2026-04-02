export type Modality = "fmri" | "eeg";

export interface GraphPayload {
  subject_id: string;
  modality: Modality;
  node_features: number[][];
  edge_index: number[][];
  edge_attr: number[];
  fc_matrix: number[][];
  dynamic_fc?: number[][][];
}

export interface PredictResponse {
  disorder_scores: Record<string, number>;
  cognitive_scores: Record<string, number>;
  graph_embedding: number[];
}

export interface RoiCoordinate {
  id: number;
  label: string;
  network: string;
  x: number;
  y: number;
  z: number;
}

