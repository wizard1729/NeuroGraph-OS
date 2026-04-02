import {
  Bar,
  BarChart,
  CartesianGrid,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

type Props = {
  disorderScores: Record<string, number>;
  cognitiveScores: Record<string, number>;
};

export default function DisorderChart({ disorderScores, cognitiveScores }: Props) {
  const disorderData = Object.entries(disorderScores).map(([name, value]) => ({ name, value: Number((value * 100).toFixed(2)) }));
  const cognitiveData = Object.entries(cognitiveScores).map(([name, value]) => ({ state: name, value: Number((value * 100).toFixed(2)) }));

  return (
    <div className="metrics-grid">
      <div className="stat-card">
        <h3>Disorder Probability</h3>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={disorderData}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.12)" />
            <XAxis dataKey="name" stroke="#b7d9ff" />
            <YAxis stroke="#b7d9ff" />
            <Tooltip />
            <Bar dataKey="value" fill="#44d1ff" radius={[8, 8, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="stat-card">
        <h3>Cognitive State Decoder</h3>
        <ResponsiveContainer width="100%" height={260}>
          <RadarChart data={cognitiveData}>
            <PolarGrid stroke="rgba(255,255,255,0.12)" />
            <PolarAngleAxis dataKey="state" stroke="#b7d9ff" />
            <PolarRadiusAxis stroke="#b7d9ff" />
            <Radar dataKey="value" stroke="#7fffd4" fill="#7fffd4" fillOpacity={0.45} />
          </RadarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
