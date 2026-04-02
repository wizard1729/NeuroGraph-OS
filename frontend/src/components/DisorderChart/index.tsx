import {
  Bar,
  BarChart,
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

export interface DisorderChartProps {
  disorderScores: Record<string, number>;
  cognitiveScores: Record<string, number>;
}

export default function DisorderChart({
  disorderScores,
  cognitiveScores
}: DisorderChartProps): JSX.Element {
  const disorderData = Object.entries(disorderScores).map(([name, value]) => ({ name, value }));
  const cognitiveData = Object.entries(cognitiveScores).map(([subject, value]) => ({ subject, value }));

  return (
    <div className="chart-grid">
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>Disorder Probability Profile</h3>
            <p className="panel-subtitle">Softmax over healthy / ASD / MDD / AD / schizophrenia.</p>
          </div>
        </div>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={disorderData}>
            <XAxis dataKey="name" tick={{ fill: "#d8f9ff", fontSize: 12 }} />
            <YAxis tick={{ fill: "#95b7c6", fontSize: 12 }} />
            <Tooltip />
            <Bar dataKey="value" fill="#49f0c1" radius={[8, 8, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="panel">
        <div className="panel-header">
          <div>
            <h3>Cognitive State Decoder</h3>
            <p className="panel-subtitle">Task-state posterior over 5 canonical cognitive modes.</p>
          </div>
        </div>
        <ResponsiveContainer width="100%" height={300}>
          <RadarChart data={cognitiveData}>
            <PolarGrid />
            <PolarAngleAxis dataKey="subject" tick={{ fill: "#d8f9ff", fontSize: 12 }} />
            <Radar dataKey="value" stroke="#84a8ff" fill="#84a8ff" fillOpacity={0.45} />
          </RadarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

