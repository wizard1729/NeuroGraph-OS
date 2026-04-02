import { render, screen } from "@testing-library/react";

import FCHeatmap from ".";

test("renders the heatmap title", () => {
  render(<FCHeatmap matrices={[[[1, 0], [0, 1]]]} title="Test Heatmap" />);
  expect(screen.getByText("Test Heatmap")).toBeInTheDocument();
});

