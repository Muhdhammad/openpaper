// Adapted from https://r.assistant-ui.com/elements-streaming-text.json (MIT, see LICENSE).
import { Fragment, useMemo } from "react";

export function StreamingText({ segments, count, streaming }) {
  const words = useMemo(() => segments.flatMap(({ text, mono }) => (
    [...text.matchAll(/(\S+)(\s*)/g)].map(([, word, space]) => ({ word, space, mono }))
  )), [segments]);
  const shown = words.slice(0, Math.max(0, count));

  return (
    <span data-slot="streaming-text">
      {shown.map(({ word, space, mono }, index) => (
        <Fragment key={index}>
          <span className="streaming-word" data-fresh={streaming && shown.length - index <= 2 || undefined}>
            {mono ? <code>{word}</code> : word}
          </span>
          {space}
        </Fragment>
      ))}
      {streaming && shown.length > 0 && <span className="streaming-caret" aria-hidden="true" />}
    </span>
  );
}

export function StreamingMarkdownTail({ children }) {
  const text = typeof children === "string" ? children : "";
  const segments = useMemo(() => [{ text }], [text]);
  const count = text.match(/\S+/g)?.length ?? 0;
  return <>{text.match(/^\s*/)?.[0]}<StreamingText segments={segments} count={count} streaming /></>;
}
