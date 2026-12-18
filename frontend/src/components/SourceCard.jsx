const MATCH_LABELS = {
  exact_term: "Khớp cụm từ",
  term_in_query: "Có trong câu hỏi",
  variant_match: "Khớp biến thể",
  semantic: "Gợi ý liên quan",
};

export default function SourceCard({ source }) {
  return (
    <article className="source-card">
      <div className="source-header">
        <strong>{source.term}</strong>
        <span className="source-badge">
          {MATCH_LABELS[source.match_type] ?? "Từ điển"}
        </span>
      </div>
      <p className="source-meaning">{source.meaning}</p>
      {source.example && <p className="source-meta">Ví dụ: “{source.example}”</p>}
      {source.variants?.length > 0 && (
        <p className="source-meta">Cách viết khác: {source.variants.join(", ")}</p>
      )}
      {source.source_url && (
        <a
          className="source-link"
          href={source.source_url}
          target="_blank"
          rel="noreferrer"
        >
          Nguồn tham khảo
        </a>
      )}
    </article>
  );
}
