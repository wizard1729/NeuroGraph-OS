import { Bar, BarChart, PolarAngleAxis, PolarGrid, Radar, RadarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

type Props = {
  disorderScores: Record<string, number>;
  cognitiveScores: Record<string, number>;
};

export function DisorderChart({ disorderScores, cognitiveScores }: Props) {
  const disorderData = Object.entries(disorderScores).map(([name, value]) => ({ name, value: Number((value * 100).toFixed(1)) }));
  const cognitiveData = Object.entries(cognitiveScores).map(([state, score]) => ({ state, score: Number((score * 100).toFixed(1)) }));

  return (
    <div className="three-column">
      <div className="panel-card">
        <h3>Disorder Probabilities</h3>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={disorderData}>
            <XAxis dataKey="name" tick={{ fill: "#ecf4ff", fontSize: 12 }} />
            <YAxis tick={{ fill: "#ecf4ff", fontSize: 12 }} />
            <Tooltip />
            <Bar dataKey="value" fill="#5ed3c1" radius={[8, 8, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="panel-card" style={{ gridColumn: "span 2" }}>
        <h3>Cognitive State Decoder</h3>
        <ResponsiveContainer width="100%" height={260}>
          <RadarChart data={cognitiveData}>
            <PolarGrid />
            <PolarAngleAxis dataKey="state" tick={{ fill: "#ecf4ff" }} />
            <Radar dataKey="score" stroke="#ff8c61" fill="#ff8c61" fillOpacity={0.35} />
            <Tooltip />
          </RadarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
