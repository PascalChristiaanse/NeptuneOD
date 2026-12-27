import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { extname, resolve, sep } from "node:path";

import { CanvasError, createCanvas, joinSession } from "@github/copilot-sdk/extension";

import { PAGE } from "./page.mjs";
import { renderMarkdown } from "./render.mjs";
import { createFigureCanvas } from "./figure_canvas.mjs";

const CANVAS_ID = "neptuneod-markdown";
const MAX_BYTES = 4 * 1024 * 1024;
const MARKDOWN_EXTENSIONS = new Set([".md", ".markdown", ".mdx", ".txt"]);

const instances = new Map();

function workspaceRoot() {
  return process.env.COPILOT_WORKSPACE_ROOT || process.cwd();
}

function resolveSource(input) {
  if (typeof input?.markdown === "string") {
    return { kind: "inline", label: input.title || "inline markdown", markdown: input.markdown };
  }

  if (typeof input?.path !== "string" || !input.path.trim()) {
    throw new CanvasError("invalid-input", "Provide either `path` or `markdown`.");
  }

  const root = resolve(workspaceRoot());
  const target = resolve(root, input.path);
  if (target !== root && !target.startsWith(root + sep)) {
    throw new CanvasError("outside-workspace", `Refusing to read outside the workspace: ${input.path}`);
  }
  if (!MARKDOWN_EXTENSIONS.has(extname(target).toLowerCase())) {
    throw new CanvasError("unsupported-file", `Not a markdown file: ${input.path}`);
  }

  return { kind: "file", label: input.path, path: target };
}

async function readSource(source) {
  if (source.kind === "inline") {
    return { markdown: source.markdown, updated: "inline" };
  }

  const info = await stat(source.path).catch(() => null);
  if (!info?.isFile()) {
    throw new CanvasError("not-found", `No such file: ${source.label}`);
  }
  if (info.size > MAX_BYTES) {
    throw new CanvasError("too-large", `File is larger than ${MAX_BYTES} bytes: ${source.label}`);
  }

  const markdown = await readFile(source.path, "utf8");
  return { markdown, updated: `updated ${info.mtime.toISOString()}` };
}

async function payloadFor(source) {
  const { markdown, updated } = await readSource(source);
  return { source: source.label, updated, html: renderMarkdown(markdown) };
}

function startServer(instanceId, source) {
  const server = createServer(async (request, response) => {
    const url = new URL(request.url, "http://127.0.0.1");

    if (url.pathname === "/content") {
      try {
        const payload = await payloadFor(source);
        response.writeHead(200, { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" });
        response.end(JSON.stringify(payload));
      } catch (error) {
        const status = error instanceof CanvasError ? 404 : 500;
        response.writeHead(status, { "content-type": "application/json; charset=utf-8" });
        response.end(JSON.stringify({ error: error.message }));
      }
      return;
    }

    if (url.pathname === "/" || url.pathname === "/index.html") {
      response.writeHead(200, { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" });
      response.end(PAGE);
      return;
    }

    response.writeHead(404, { "content-type": "text/plain; charset=utf-8" });
    response.end("Not found");
  });

  return new Promise((resolveServer, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      resolveServer({ server, url: `http://127.0.0.1:${port}/`, instanceId });
    });
  });
}

async function stopServer(instanceId) {
  const instance = instances.get(instanceId);
  if (!instance) return;
  instances.delete(instanceId);
  await new Promise((done) => instance.server.close(done));
}

const canvas = createCanvas({
  id: CANVAS_ID,
  displayName: "Markdown",
  description: "Renders a markdown file from the workspace, with a refresh action.",
  inputSchema: {
    type: "object",
    properties: {
      path: { type: "string", description: "Workspace-relative path to a markdown file." },
      markdown: { type: "string", description: "Inline markdown to render instead of a file." },
      title: { type: "string", description: "Label shown for inline markdown." },
    },
    additionalProperties: false,
  },
  actions: [
    {
      name: "refresh",
      description: "Re-read the source and re-render the canvas.",
      inputSchema: { type: "object", properties: {}, additionalProperties: false },
      handler: async ({ instanceId }) => {
        const instance = instances.get(instanceId);
        if (!instance) throw new CanvasError("not-open", `Canvas instance ${instanceId} is not open.`);
        const payload = await payloadFor(instance.source);
        return { source: payload.source, updated: payload.updated };
      },
    },
  ],
  open: async ({ instanceId, input }) => {
    const existing = instances.get(instanceId);
    if (existing && !input?.path && !input?.markdown) {
      return { url: existing.url, title: existing.source.label, status: "ready" };
    }

    const source = resolveSource(input);
    await stopServer(instanceId);
    const { server, url } = await startServer(instanceId, source);
    instances.set(instanceId, { server, url, source });
    return { url, title: source.label, status: "ready" };
  },
  onClose: async ({ instanceId }) => {
    await stopServer(instanceId);
  },
});

const session = await joinSession({ canvases: [canvas, createFigureCanvas()] });
await session.log(`markdown canvas ready (${CANVAS_ID})`);
