const INLINE_MARKDOWN = /(\*\*.+?\*\*|__.+?__|\*[^*]+\*|_[^_]+_|`[^`]+`)/g;

function renderInline(text, keyPrefix) {
  return text.split(INLINE_MARKDOWN).filter(Boolean).map((part, index) => {
    const key = `${keyPrefix}-${index}`;

    if ((part.startsWith("**") && part.endsWith("**")) || (part.startsWith("__") && part.endsWith("__"))) {
      return <strong key={key}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("*") && part.endsWith("*")) {
      return <em key={key}>{part.slice(1, -1)}</em>;
    }
    if (part.startsWith("_") && part.endsWith("_")) {
      return <em key={key}>{part.slice(1, -1)}</em>;
    }
    if (part.startsWith("`") && part.endsWith("`")) {
      return <code key={key}>{part.slice(1, -1)}</code>;
    }
    return part;
  });
}

export default function FormattedText({ text }) {
  const blocks = [];
  let paragraph = [];
  let listType = null;
  let listItems = [];

  const flushParagraph = () => {
    if (paragraph.length) {
      blocks.push(<p key={`p-${blocks.length}`}>{renderInline(paragraph.join(" "), `p-${blocks.length}`)}</p>);
      paragraph = [];
    }
  };

  const flushList = () => {
    if (listItems.length) {
      const List = listType === "ordered" ? "ol" : "ul";
      blocks.push(
        <List key={`list-${blocks.length}`}>
          {listItems.map((item, index) => (
            <li key={index}>{renderInline(item, `list-${blocks.length}-${index}`)}</li>
          ))}
        </List>,
      );
      listType = null;
      listItems = [];
    }
  };

  for (const rawLine of String(text ?? "").replace(/\r/g, "").split("\n")) {
    const line = rawLine.trim();
    const unordered = line.match(/^[-*]\s+(.+)$/);
    const ordered = line.match(/^\d+[.)]\s+(.+)$/);
    const match = unordered ?? ordered;

    if (match) {
      flushParagraph();
      const nextType = ordered ? "ordered" : "unordered";
      if (listType && listType !== nextType) flushList();
      listType = nextType;
      listItems.push(match[1]);
      continue;
    }

    flushList();
    if (line) paragraph.push(line);
    else flushParagraph();
  }

  flushList();
  flushParagraph();

  return <div className="formatted-text">{blocks}</div>;
}
