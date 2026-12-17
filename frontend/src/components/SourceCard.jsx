export default function SourceCard({ source }) {
  return (
    <div className="source-card">
      <div className="source-header">
        <strong>{source.term}</strong>
        <span className="source-badge">
          {(source.score * 100).toFixed(0)}% · {source.match_type}
        </span>
      </div>
      <p className="source-meaning">{source.meaning}</p>
      {source.example && <p className="source-meta">Ví dụ: "{source.example}"</p>}
      {source.variants?.length > 0 && (
        <p className="source-meta">Biến thể: {source.variants.join(", ")}</p>
      )}
    </div>
  );
}
