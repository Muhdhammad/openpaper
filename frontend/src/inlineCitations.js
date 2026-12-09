const citationMarker = /\[\[cite:(\d+)\]\]/g;
const literalTags = new Set(["a", "pre", "code", "math", "svg"]);

export function hidePendingCitation(text) {
  const start = text.lastIndexOf("[[");
  if (start < 0) return text;
  const tail = text.slice(start);
  return "[[cite:".startsWith(tail) || /^\[\[cite:\d+\]?$/.test(tail) ? text.slice(0, start) : text;
}

export function markInlineCitations({ sources }) {
  const available = new Set(sources.map((source) => source.citation_id));
  return (tree) => { replaceMarkers(tree, available); };
}

function replaceMarkers(parent, available) {
  if (!parent.children || literalTags.has(parent.tagName) || parent.properties?.className?.includes("katex")) return;
  parent.children = parent.children.flatMap((child) => {
    if (child.type !== "text") {
      replaceMarkers(child, available);
      return child;
    }
    const pieces = [];
    let offset = 0;
    for (const match of child.value.matchAll(citationMarker)) {
      if (match.index > offset) pieces.push({ type: "text", value: child.value.slice(offset, match.index) });
      const index = Number(match[1]);
      if (available.has(index)) pieces.push({
        type: "element", tagName: "openpaper-inline-citation", properties: { "data-source": index }, children: [],
      });
      offset = match.index + match[0].length;
    }
    if (!offset) return child;
    if (offset < child.value.length) pieces.push({ type: "text", value: child.value.slice(offset) });
    return pieces;
  });
}
