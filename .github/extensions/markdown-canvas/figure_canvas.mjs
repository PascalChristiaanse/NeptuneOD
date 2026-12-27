import { spawn, spawnSync } from "node:child_process";
import { stat } from "node:fs/promises";
import { dirname, extname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

import { CanvasError, createCanvas } from "@github/copilot-sdk/extension";

const SERVER_SCRIPT = join(dirname(fileURLToPath(import.meta.url)), "fig_server.py");
const READY_TIMEOUT_MS = 30000;
const PYTHON_CANDIDATES = [
  process.env.NEPTUNEOD_PYTHON,
  "python3",
  "python",
  "/home/pascal/miniconda3/envs/NeptuneOD/bin/python",
].filter(Boolean);

let cachedPython;

function workspaceRoot() {
  return process.env.COPILOT_WORKSPACE_ROOT || process.cwd();
}

function pythonExecutable() {
  if (cachedPython) return cachedPython;
  for (const candidate of PYTHON_CANDIDATES) {
    if (spawnSync(candidate, ["-c", "import matplotlib"], { stdio: "ignore" }).status === 0) {
      cachedPython = candidate;
      return candidate;
    }
  }
  throw new CanvasError(
    "no-python",
    "No Python interpreter with matplotlib was found. Set NEPTUNEOD_PYTHON to one.",
  );
}

function resolveFigure(input) {
  if (typeof input?.path !== "string" || !input.path.trim()) {
    throw new CanvasError("invalid-input", "Provide `path` to a .fig file.");
  }

  const root = resolve(workspaceRoot());
  const target = resolve(root, input.path);
  if (target !== root && !target.startsWith(root + sep)) {
    throw new CanvasError("outside-workspace", `Refusing to read outside the workspace: ${input.path}`);
  }
  if (extname(target).toLowerCase() !== ".fig") {
    throw new CanvasError("unsupported-file", `Not a .fig file: ${input.path}`);
  }

  return { label: input.path, path: target };
}

function startFigureServer(source) {
  return new Promise((resolveServer, reject) => {
    const child = spawn(pythonExecutable(), [SERVER_SCRIPT, source.path], {
      stdio: ["pipe", "pipe", "pipe"],
    });

    let settled = false;
    let buffer = "";
    let stderr = "";

    const timer = setTimeout(() => {
      finish(new CanvasError("timeout", `The figure server did not start within ${READY_TIMEOUT_MS} ms.`));
    }, READY_TIMEOUT_MS);

    function finish(error, value) {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (error) {
        child.kill();
        reject(error);
      } else {
        resolveServer(value);
      }
    }

    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk) => {
      buffer += chunk;
      const line = buffer.split("\n").find((entry) => entry.startsWith("FIG_READY "));
      if (!line) return;
      finish(null, { child, url: line.trim().split(/\s+/)[1] });
    });

    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });

    child.on("error", (error) => {
      finish(new CanvasError("spawn-failed", `Could not start the figure server: ${error.message}`));
    });

    child.on("exit", (code) => {
      finish(
        new CanvasError(
          "server-exited",
          `The figure server exited with code ${code}.${stderr ? ` ${stderr.trim()}` : ""}`,
        ),
      );
    });
  });
}

export function createFigureCanvas() {
  const instances = new Map();

  const killAll = () => {
    for (const instance of instances.values()) instance.child.kill();
  };
  process.on("exit", killAll);
  process.on("SIGTERM", killAll);
  process.on("SIGINT", killAll);

  async function stop(instanceId) {
    const instance = instances.get(instanceId);
    if (!instance) return;
    instances.delete(instanceId);
    instance.child.kill();
  }

  async function start(instanceId, source) {
    const started = await startFigureServer(source);
    instances.set(instanceId, { ...started, source });
    return { url: started.url, title: source.label, status: "ready" };
  }

  return createCanvas({
    id: "neptuneod-figure",
    displayName: "Figure",
    description: "Opens a pickled Matplotlib .fig with the interactive navigation toolbar.",
    inputSchema: {
      type: "object",
      properties: {
        path: {
          type: "string",
          description: "Workspace-relative path to a .fig file. Omit to reopen the current figure.",
        },
      },
      additionalProperties: false,
    },
    actions: [
      {
        name: "reload",
        description: "Restart the figure server and re-render the figure.",
        inputSchema: { type: "object", properties: {}, additionalProperties: false },
        handler: async ({ instanceId }) => {
          const instance = instances.get(instanceId);
          if (!instance) throw new CanvasError("not-open", `Canvas instance ${instanceId} is not open.`);
          const source = instance.source;
          await stop(instanceId);
          return start(instanceId, source);
        },
      },
    ],
    open: async ({ instanceId, input }) => {
      const existing = instances.get(instanceId);
      if (existing && !input?.path) {
        return { url: existing.url, title: existing.source.label, status: "ready" };
      }

      const source = resolveFigure(input);
      const info = await stat(source.path).catch(() => null);
      if (!info?.isFile()) throw new CanvasError("not-found", `No such file: ${source.label}`);

      await stop(instanceId);
      return start(instanceId, source);
    },
    onClose: async ({ instanceId }) => {
      await stop(instanceId);
    },
  });
}
