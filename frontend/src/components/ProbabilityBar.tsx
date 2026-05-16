type Props = {
  label: string;
  value: number;
};

export function ProbabilityBar({ label, value }: Props) {
  const percent = Math.round(value * 1000) / 10;
  return (
    <div className="probability">
      <div className="probability__header">
        <span>{label}</span>
        <strong>{percent.toFixed(1)}%</strong>
      </div>
      <div className="probability__track">
        <div className="probability__fill" style={{ width: `${Math.max(0, Math.min(percent, 100))}%` }} />
      </div>
    </div>
  );
}

