import jsPDF from "jspdf";

import type { GraphPayload, PredictResponse } from "../types";

export function generateClinicalReport(
  graph: GraphPayload,
  prediction: PredictResponse,
  lesionSummary: unknown,
  drugSummary: unknown
): void {
  const pdf = new jsPDF({ unit: "pt", format: "a4" });
  const disorderRows = Object.entries(prediction.disorder_scores)
    .map(([label, value]) => `${label}: ${(value * 100).toFixed(1)}%`)
    .join("\n");
  const cognitiveRows = Object.entries(prediction.cognitive_scores)
    .map(([label, value]) => `${label}: ${(value * 100).toFixed(1)}%`)
    .join("\n");

  pdf.setFontSize(22);
  pdf.text("NeuroGraph OS Clinical Report", 48, 56);
  pdf.setFontSize(11);
  pdf.text(`Subject: ${graph.subject_id}`, 48, 92);
  pdf.text(`Modality: ${graph.modality.toUpperCase()}`, 48, 108);
  pdf.text("Disorder profile", 48, 146);
  pdf.text(disorderRows, 48, 168);
  pdf.text("Cognitive state decoder", 48, 280);
  pdf.text(cognitiveRows, 48, 302);
  pdf.text("Lesion simulation summary", 48, 414);
  pdf.text(JSON.stringify(lesionSummary, null, 2).slice(0, 700), 48, 436);
  pdf.text("Drug simulation summary", 48, 620);
  pdf.text(JSON.stringify(drugSummary, null, 2).slice(0, 500), 48, 642);
  pdf.save(`${graph.subject_id}_neurograph_report.pdf`);
}

