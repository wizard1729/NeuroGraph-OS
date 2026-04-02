import { render, screen } from "@testing-library/react";
import DisorderChart from "./DisorderChart";

describe("DisorderChart", () => {
  it("renders both chart titles", () => {
    render(
      <DisorderChart
        disorderScores={{ healthy: 0.5, asd: 0.1, mdd: 0.1, alzheimers: 0.2, schizophrenia: 0.1 }}
        cognitiveScores={{ rest: 0.4, working_memory: 0.2, social_cognition: 0.1, language: 0.2, motor: 0.1 }}
      />
    );
    expect(screen.getByText("Disorder Probability")).toBeInTheDocument();
    expect(screen.getByText("Cognitive State Decoder")).toBeInTheDocument();
  });
});
