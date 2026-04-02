import { render, screen } from "@testing-library/react";
import FCHeatmap from "./FCHeatmap";

describe("FCHeatmap", () => {
  it("renders the time scrubber", () => {
    render(<FCHeatmap matrices={[[[0, 0], [0, 0]], [[0.2, -0.2], [-0.2, 0.2]]]} />);
    expect(screen.getByLabelText("Functional connectivity heatmap")).toBeInTheDocument();
    expect(screen.getByLabelText("Time window")).toBeInTheDocument();
  });
});
