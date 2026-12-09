const answerPreamble = /^\s*Based on (?:the )?(?:provided|supplied) context,\s+here(?: is|['’]s) (?:a |the )?(?:summary|answer)(?: of the paper)?\s*:\s*/i;

const markdownSyntax = /(?<literal>^ {0,3}(?<fence>`{3,}|~{3,})[^\n]*(?:\n[\s\S]*?(?:^ {0,3}\k<fence>[ \t]*(?=\r?$)|(?![\s\S])))?|(?<backticks>`+)[^\n]*?\k<backticks>|\$\$[\s\S]*?\$\$|(?<!\\)\$(?:\\.|[^$\n\\])+\$)|(?<!\\)\\\[(?<display>[\s\S]+?)\\\]|(?<!\\)\\\((?<inline>[^\n]+?)\\\)|(?<legacy>\([^()\n]*\\[a-zA-Z]+\b[^()\n]*\))/gm;

export function formatAnswerMarkdown(text) {
  return text.replace(answerPreamble, "").replace(markdownSyntax, (...args) => {
    const [match] = args;
    const { display, inline, legacy } = args.at(-1);
    if (display !== undefined) return `\n\n$$\n${display.trim()}\n$$\n\n`;
    if (inline !== undefined || legacy !== undefined) return `$${inline ?? legacy}$`;
    return match;
  });
}
