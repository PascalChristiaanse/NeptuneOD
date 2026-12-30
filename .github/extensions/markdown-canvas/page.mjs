export const PAGE = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Markdown</title>
<style>
  :root {
    color-scheme: light dark;
    --fg: var(--vscode-editor-foreground, #1f2328);
    --bg: var(--vscode-editor-background, #ffffff);
    --muted: var(--vscode-descriptionForeground, #59636e);
    --border: var(--vscode-panel-border, #d1d9e0);
    --code-bg: var(--vscode-textCodeBlock-background, #f6f8fa);
    --link: var(--vscode-textLink-foreground, #0969da);
    --accent: var(--vscode-focusBorder, #0969da);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--fg);
    font: 15px/1.6 var(--vscode-font-family, -apple-system, "Segoe UI", sans-serif);
  }
  header {
    position: sticky;
    top: 0;
    z-index: 2;
    display: flex;
    gap: 12px;
    align-items: center;
    padding: 8px 20px;
    background: var(--bg);
    border-bottom: 1px solid var(--border);
  }
  header .path {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    color: var(--muted);
    font-family: var(--vscode-editor-font-family, monospace);
    font-size: 12px;
  }
  button {
    font: inherit;
    font-size: 12px;
    padding: 4px 12px;
    color: var(--fg);
    background: transparent;
    border: 1px solid var(--border);
    border-radius: 4px;
    cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
  main {
    max-width: 62rem;
    margin: 0 auto;
    padding: 24px 20px 96px;
  }
  h1, h2, h3, h4, h5, h6 { line-height: 1.25; margin: 1.6em 0 0.6em; }
  h1 { font-size: 1.9em; border-bottom: 1px solid var(--border); padding-bottom: 0.3em; }
  h2 { font-size: 1.45em; border-bottom: 1px solid var(--border); padding-bottom: 0.25em; }
  h3 { font-size: 1.2em; }
  h4 { font-size: 1.05em; }
  p, ul, ol, blockquote, table, pre { margin: 0 0 1em; }
  a { color: var(--link); }
  code {
    font-family: var(--vscode-editor-font-family, monospace);
    font-size: 0.88em;
    background: var(--code-bg);
    padding: 0.15em 0.35em;
    border-radius: 4px;
  }
  pre {
    background: var(--code-bg);
    padding: 12px 14px;
    border-radius: 6px;
    overflow-x: auto;
  }
  pre code { background: none; padding: 0; font-size: 0.86em; }
  pre.frontmatter { color: var(--muted); font-size: 0.82em; }
  blockquote {
    margin-left: 0;
    padding: 0 1em;
    color: var(--muted);
    border-left: 3px solid var(--border);
  }
  table { border-collapse: collapse; display: block; overflow-x: auto; }
  th, td { border: 1px solid var(--border); padding: 6px 12px; text-align: left; }
  th { background: var(--code-bg); }
  hr { border: 0; border-top: 1px solid var(--border); margin: 2em 0; }
  img { max-width: 100%; }
  li > ul, li > ol { margin: 0.25em 0 0.25em; }
  .status { color: var(--muted); font-size: 12px; }
  .error { color: var(--vscode-errorForeground, #cf222e); }
</style>
</head>
<body>
<header>
  <span class="path" id="path">markdown</span>
  <span class="status" id="status" role="status" aria-live="polite"></span>
  <button type="button" id="refresh">Refresh</button>
</header>
<main id="content"></main>
<script>
  const content = document.getElementById("content");
  const pathLabel = document.getElementById("path");
  const status = document.getElementById("status");

  async function load() {
    status.textContent = "Loading…";
    status.className = "status";
    try {
      const response = await fetch("content", { cache: "no-store" });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || response.statusText);
      content.innerHTML = payload.html;
      pathLabel.textContent = payload.source;
      status.textContent = payload.updated;
    } catch (error) {
      status.textContent = String(error.message || error);
      status.className = "status error";
    }
  }

  document.getElementById("refresh").addEventListener("click", load);
  load();
</script>
</body>
</html>
`;
