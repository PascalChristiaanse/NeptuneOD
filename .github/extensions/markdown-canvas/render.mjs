const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" };

export function escapeHtml(text) {
  return String(text).replace(/[&<>"]/g, (char) => ESCAPES[char]);
}

function inline(text) {
  const codes = [];
  let out = escapeHtml(text).replace(/`([^`]+)`/g, (_, code) => {
    codes.push(`<code>${code}</code>`);
    return `\u0000${codes.length - 1}\u0000`;
  });

  out = out
    .replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, '<img alt="$1" src="$2">')
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2">$1</a>')
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/(^|[^_\w])_([^_\n]+)_/g, "$1<em>$2</em>")
    .replace(/~~([^~]+)~~/g, "<del>$1</del>");

  return out.replace(/\u0000(\d+)\u0000/g, (_, index) => codes[Number(index)]);
}

const LIST_ITEM = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
const HEADING = /^(#{1,6})\s+(.*)$/;
const FENCE = /^\s*(`{3,}|~{3,})\s*([\w+-]*)\s*$/;
const RULE = /^\s*([-*_])(\s*\1){2,}\s*$/;
const TABLE_DIVIDER = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

function splitRow(line) {
  let row = line.trim().replace(/\\\|/g, "\u0001");

  // A pipe inside a code span is content, not a cell boundary.
  const spans = [];
  row = row.replace(/`[^`]*`/g, (span) => {
    spans.push(span.replace(/\|/g, "\u0002"));
    return `\u0003${spans.length - 1}\u0003`;
  });

  if (row.startsWith("|")) row = row.slice(1);
  if (row.endsWith("|")) row = row.slice(0, -1);

  return row.split("|").map((cell) =>
    cell
      .replace(/\u0003(\d+)\u0003/g, (_, index) => spans[Number(index)])
      .replace(/\u0002/g, "|")
      .replace(/\u0001/g, "|")
      .trim(),
  );
}

function renderTable(header, divider, rows) {
  const alignments = splitRow(divider).map((cell) => {
    const left = cell.startsWith(":");
    const right = cell.endsWith(":");
    if (left && right) return "center";
    if (right) return "right";
    if (left) return "left";
    return null;
  });

  const cell = (tag, text, index) => {
    const align = alignments[index];
    const style = align ? ` style="text-align:${align}"` : "";
    return `<${tag}${style}>${inline(text)}</${tag}>`;
  };

  const head = splitRow(header).map((text, index) => cell("th", text, index)).join("");
  const body = rows
    .map((row) => `<tr>${splitRow(row).map((text, index) => cell("td", text, index)).join("")}</tr>`)
    .join("");

  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function renderList(items) {
  let index = 0;

  function build(indent) {
    const ordered = items[index].ordered;
    const tag = ordered ? "ol" : "ul";
    let out = `<${tag}>`;

    while (index < items.length && items[index].indent >= indent) {
      if (items[index].indent > indent) {
        out += build(items[index].indent);
        continue;
      }
      if (items[index].ordered !== ordered) break;

      let content = inline(items[index++].text);
      const task = content.match(/^\[([ xX])\]\s+([\s\S]*)$/);
      if (task) {
        const checked = task[1].toLowerCase() === "x" ? " checked" : "";
        content = `<input type="checkbox" disabled${checked}> ${task[2]}`;
      }

      let nested = "";
      while (index < items.length && items[index].indent > indent) {
        nested += build(items[index].indent);
      }
      out += `<li>${content}${nested}</li>`;
    }

    return `${out}</${tag}>`;
  }

  return build(items[0].indent);
}

export function renderMarkdown(markdown) {
  const lines = String(markdown).replace(/\r\n?/g, "\n").split("\n");
  const blocks = [];
  let index = 0;

  if (lines[0] === "---") {
    const end = lines.indexOf("---", 1);
    if (end > 0) {
      blocks.push(`<pre class="frontmatter">${escapeHtml(lines.slice(1, end).join("\n"))}</pre>`);
      index = end + 1;
    }
  }

  while (index < lines.length) {
    const line = lines[index];

    if (!line.trim()) {
      index += 1;
      continue;
    }

    const fence = line.match(FENCE);
    if (fence) {
      const marker = fence[1];
      const language = fence[2];
      const closing = new RegExp(`^\\s*${marker[0]}{${marker.length},}\\s*$`);
      const body = [];
      index += 1;
      while (index < lines.length && !closing.test(lines[index])) {
        body.push(lines[index++]);
      }
      index += 1;
      const className = language ? ` class="language-${escapeHtml(language)}"` : "";
      blocks.push(`<pre><code${className}>${escapeHtml(body.join("\n"))}</code></pre>`);
      continue;
    }

    const heading = line.match(HEADING);
    if (heading) {
      const level = heading[1].length;
      blocks.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      index += 1;
      continue;
    }

    if (RULE.test(line)) {
      blocks.push("<hr>");
      index += 1;
      continue;
    }

    if (line.includes("|") && index + 1 < lines.length && TABLE_DIVIDER.test(lines[index + 1])) {
      const header = line;
      const divider = lines[index + 1];
      const rows = [];
      index += 2;
      while (index < lines.length && lines[index].includes("|") && lines[index].trim()) {
        rows.push(lines[index++]);
      }
      blocks.push(renderTable(header, divider, rows));
      continue;
    }

    if (line.trimStart().startsWith(">")) {
      const quoted = [];
      while (index < lines.length && lines[index].trimStart().startsWith(">")) {
        quoted.push(lines[index++].replace(/^\s*>\s?/, ""));
      }
      blocks.push(`<blockquote>${renderMarkdown(quoted.join("\n"))}</blockquote>`);
      continue;
    }

    if (LIST_ITEM.test(line)) {
      const items = [];
      while (index < lines.length) {
        const match = lines[index].match(LIST_ITEM);
        if (match) {
          items.push({
            indent: match[1].replace(/\t/g, "  ").length,
            ordered: /\d/.test(match[2]),
            text: match[3],
          });
          index += 1;
          continue;
        }
        if (lines[index].trim() && /^\s{2,}/.test(lines[index]) && items.length) {
          items[items.length - 1].text += ` ${lines[index].trim()}`;
          index += 1;
          continue;
        }
        // Lazy continuation: an unindented line that starts no new block
        // belongs to the item above it.
        const next = lines[index];
        if (
          items.length &&
          next.trim() &&
          !FENCE.test(next) &&
          !HEADING.test(next) &&
          !RULE.test(next) &&
          !next.trimStart().startsWith(">") &&
          !(next.includes("|") && index + 1 < lines.length && TABLE_DIVIDER.test(lines[index + 1]))
        ) {
          items[items.length - 1].text += ` ${next.trim()}`;
          index += 1;
          continue;
        }
        break;
      }
      blocks.push(renderList(items));
      continue;
    }

    const paragraph = [];
    while (index < lines.length && lines[index].trim()) {
      const next = lines[index];
      if (paragraph.length && (FENCE.test(next) || HEADING.test(next) || LIST_ITEM.test(next))) break;
      paragraph.push(next.trim());
      index += 1;
    }
    blocks.push(`<p>${inline(paragraph.join(" "))}</p>`);
  }

  return blocks.join("\n");
}
