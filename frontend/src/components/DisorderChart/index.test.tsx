import { render, screen } from "@testing-library/react";

import DisorderChart from ".";

test("renders chart headings", () => {
  render(
    <DisorderChart
      disorderScores={{ healthy: 0.5, ASD: 0.1 }}
      cognitiveScores={{ rest: 0.3, language: 0.2 }}
    />
  );
  expect(screen.getByText("Disorder Probability Profile")).toBeInTheDocument();
  expect(screen.getByText("Cognitive State Decoder")).toBeInTheDocument();
});

