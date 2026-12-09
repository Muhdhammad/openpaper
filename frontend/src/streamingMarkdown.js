const unanimatedTags = new Set(["pre", "code", "math", "svg"]);

export function markStreamingTail() {
  return (tree) => { markLastText(tree); };
}

function markLastText(parent) {
  if (!parent.children || unanimatedTags.has(parent.tagName) || parent.properties?.className?.includes("katex")) return false;
  for (let index = parent.children.length - 1; index >= 0; index -= 1) {
    const child = parent.children[index];
    if (child.type === "text" && /\S/.test(child.value)) {
      parent.children[index] = { type: "element", tagName: "openpaper-streaming-text", properties: {}, children: [child] };
      return true;
    }
    if (markLastText(child)) return true;
  }
  return false;
}
