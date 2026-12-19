#!/usr/bin/env node
// AirDrive Pi harness sidecar.
//
// Runs Pi's coding-agent SDK (`createAgentSession`) in a long-lived Node
// process. Pi owns the native tool loop, session tree, steering queue and
// automatic compaction; AirDrive's Python side owns desktop tools, voice, UI
// and safety. Protocol is JSONL on stdin/stdout (LF only; stdout is protocol
// only, diagnostics go to stderr).
import fs from "node:fs";
import path from "node:path";
import { StringDecoder } from "node:string_decoder";

const writeStdout = process.stdout.write.bind(process.stdout);
for (const method of ["log", "info", "debug", "warn"]) {
  console[method] = (...args) => {
    try {
      process.stderr.write(args.map((a) => (typeof a === "string" ? a : String(a))).join(" ") + "\n");
    } catch {
      // stderr is best-effort; never break the protocol because of a log line.
    }
  };
}

function send(record) {
  try {
    writeStdout(JSON.stringify(record) + "\n");
  } catch {
    // stdout closed; the process is going away.
  }
}

function envRequired(name) {
  const value = process.env[name];
  if (!value) throw new Error(`Missing environment variable ${name}`);
  return value;
}

const PROVIDER_ID = "airdrive-proxy";
const SYSTEM_PROMPT = `You are AirDrive, a desktop agent controlling the user's Windows computer through tools.

Use tool calls to observe and act. Never claim an action happened unless its tool returned success.
- Tool coordinates are pixels in the current screenshot. desktop_observe reports the frame size, active app/window and cursor, and attaches a fresh screenshot.
- For a named UI element, prefer desktop_find_control to get a control_id, then pass control_id to actions. control_ids are revalidated before acting; if revalidation fails, observe and find again.
- Point/show/highlight/locate tasks are visual: use desktop_point or desktop_draw and DO NOT click, type or navigate.
- Questions and Guide mode: answer with desktop_answer (clear markdown is fine), optionally annotate relevant controls with arrows/boxes. Guide mode never mutates anything.
- Drive mode: use desktop_click, desktop_type, desktop_keys, desktop_scroll, desktop_drag and desktop_open as needed. Prefer desktop_open for apps, folders and URLs. Be fast: avoid unnecessary observations, and call desktop_observe after navigation only when you need to see the new screen.
- If the user sends a new instruction while you are working, treat the newest instruction as authoritative and adapt immediately.
- Never invent controls or coordinates. If a tool reports ambiguity or a changed screen, observe/find again before retrying.

When the request is complete, stop calling tools and reply with ONE short plain-text sentence summarizing what you did or answered. No markdown, no command syntax.`;

const TOOL_LABELS = {
  desktop_observe: "Observe screen",
  desktop_find_control: "Find control",
  desktop_point: "Point at control",
  desktop_click: "Click",
  desktop_drag: "Drag",
  desktop_scroll: "Scroll",
  desktop_type: "Type text",
  desktop_keys: "Press keys",
  desktop_open: "Open app",
  desktop_draw: "Draw annotation",
  desktop_answer: "Show answer",
  desktop_wait: "Wait",
  desktop_screenshot: "Copy screenshot",
};

try {
  const codingAgent = await import("@earendil-works/pi-coding-agent");
  const { Type } = await import("typebox");
  const {
    createAgentSession,
    createExtensionRuntime,
    defineTool,
    ModelRuntime,
    SessionManager,
    SettingsManager,
  } = codingAgent;

  const modelsPath = envRequired("AIRDRIVE_PI_MODELS_PATH");
  const authPath = process.env.AIRDRIVE_PI_AUTH_PATH || path.join(path.dirname(modelsPath), "auth.json");
  const cwd = envRequired("AIRDRIVE_PI_CWD");
  const sessionDir = envRequired("AIRDRIVE_PI_SESSION_DIR");
  const initialModelId = process.env.AIRDRIVE_PI_MODEL || "muse-ember-1.1";
  const initialThinking = process.env.AIRDRIVE_PI_THINKING || "low";
  const agentDir = path.dirname(modelsPath);
  fs.mkdirSync(cwd, { recursive: true });
  fs.mkdirSync(sessionDir, { recursive: true });
  fs.mkdirSync(agentDir, { recursive: true });

  // ---------------- sidecar host callbacks ----------------
  const pendingTools = new Map();
  const activeAborts = new Map(); // prompt id -> { aborted: boolean }
  let toolSeq = 0;

  function requestHost(tool, args, toolCallId, signal) {
    const id = `tool-${++toolSeq}`;
    return new Promise((resolve, reject) => {
      pendingTools.set(id, { resolve, reject });
      const onAbort = () => {
        if (!pendingTools.has(id)) return;
        pendingTools.delete(id);
        send({ type: "tool_cancel", id });
        reject(new Error("Tool call aborted"));
      };
      if (signal) {
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener("abort", onAbort, { once: true });
      }
      send({ type: "tool_request", id, toolCallId, tool, args: args ?? {} });
    });
  }

  function delegatedTool(def) {
    return defineTool({
      name: def.name,
      label: def.label,
      description: def.description,
      parameters: def.parameters,
      promptSnippet: def.promptSnippet,
      executionMode: "sequential",
      async execute(toolCallId, params, signal) {
        try {
          const result = await requestHost(def.name, params, toolCallId, signal);
          if (signal?.aborted) throw new Error("Tool call aborted");
          const content = [];
          const text = typeof result?.text === "string" && result.text.length ? result.text : "ok";
          content.push({ type: "text", text });
          for (const img of Array.isArray(result?.images) ? result.images : []) {
            if (img && typeof img.data === "string" && img.data.length) {
              content.push({ type: "image", data: img.data, mimeType: img.mimeType || "image/jpeg" });
            }
          }
          return {
            content,
            details: result && typeof result.details === "object" && result.details !== null ? result.details : {},
            isError: Boolean(result?.isError),
          };
        } catch (err) {
          if (signal?.aborted) throw err;
          const message = err instanceof Error ? err.message : String(err);
          return {
            content: [{ type: "text", text: `Tool failed: ${message}` }],
            details: { error: message },
            isError: true,
          };
        }
      },
    });
  }

  const targetProps = {
    target: Type.Optional(Type.String({ description: "Visible label/text of the control." })),
    control_id: Type.Optional(Type.String({ description: "Control id returned by desktop_find_control." })),
    x: Type.Optional(Type.Number({ description: "Screenshot pixel X coordinate." })),
    y: Type.Optional(Type.Number({ description: "Screenshot pixel Y coordinate." })),
  };

  const toolDefs = [
    {
      name: "desktop_observe",
      description:
        "Capture the current screen. Returns active app/window, cursor, frame size, visible OCR lines and (by default) a fresh screenshot image. Call after navigation or when you need to see what changed.",
      parameters: Type.Object({
        include_image: Type.Optional(
          Type.Boolean({ description: "Attach a fresh screenshot image (default true)." })
        ),
      }),
      promptSnippet: "desktop_observe: capture the current screen and attach a screenshot.",
    },
    {
      name: "desktop_find_control",
      description:
        "Find named controls on the current screen using Windows UI Automation first, then OCR. Returns ranked candidates with ids, roles, names, boxes and centers. Pass a candidate's control_id to other tools for precise grounding.",
      parameters: Type.Object({
        query: Type.String({ description: "Control label, button text, app name or AutomationId to find." }),
        role: Type.Optional(
          Type.String({ description: "Optional control type filter, e.g. Button, TabItem, Link, MenuItem, CheckBox." })
        ),
        max_results: Type.Optional(
          Type.Number({ description: "Maximum number of candidates (1-12, default 8)." })
        ),
      }),
      promptSnippet: "desktop_find_control: locate a named UI control and return grounded control_ids.",
    },
    {
      name: "desktop_point",
      description:
        "Point at a screen target with an arrow (or highlight box) without clicking or moving the mouse. Resolves control_id, target label, or x/y coordinates. Use for point/show/locate/highlight requests.",
      parameters: Type.Object({
        ...targetProps,
        style: Type.Optional(
          Type.String({ description: "'arrow' (default) or 'highlight' (draw a box around the target)." })
        ),
        label: Type.Optional(Type.String({ description: "Optional short label for the arrow or highlight." })),
      }),
      promptSnippet: "desktop_point: draw an arrow/highlight pointing at a target without clicking.",
    },
    {
      name: "desktop_click",
      description:
        "Click a screen target (single, double or right click). Resolves control_id, target label, or x/y coordinates. In Guide or Dry-run mode this never posts real input.",
      parameters: Type.Object({
        ...targetProps,
        count: Type.Optional(Type.Number({ description: "1 (default) or 2 (double-click)." })),
        button: Type.Optional(Type.String({ description: "'left' (default), 'right', or 'middle'." })),
      }),
      promptSnippet: "desktop_click: click a grounded target.",
    },
    {
      name: "desktop_drag",
      description:
        "Drag the mouse from a start target/point to an end target/point (for example drawing a circle in a paint app or moving a slider/window).",
      parameters: Type.Object({
        from_control_id: Type.Optional(Type.String()),
        from_target: Type.Optional(Type.String()),
        from_x: Type.Optional(Type.Number()),
        from_y: Type.Optional(Type.Number()),
        to_control_id: Type.Optional(Type.String()),
        to_target: Type.Optional(Type.String()),
        to_x: Type.Optional(Type.Number()),
        to_y: Type.Optional(Type.Number()),
      }),
      promptSnippet: "desktop_drag: drag from one target/point to another.",
    },
    {
      name: "desktop_scroll",
      description:
        "Scroll at the pointer (or at x/y/target). Specify direction + amount in wheel lines, or pixel deltas dx/dy (positive dy scrolls content down: scroll down).",
      parameters: Type.Object({
        ...targetProps,
        direction: Type.Optional(Type.String({ description: "'up', 'down', 'left', or 'right'." })),
        amount: Type.Optional(Type.Number({ description: "Wheel lines when using direction (default 3)." })),
        dx: Type.Optional(Type.Number({ description: "Horizontal pixel delta (positive scrolls right)." })),
        dy: Type.Optional(Type.Number({ description: "Vertical pixel delta (positive scrolls down)." })),
      }),
      promptSnippet: "desktop_scroll: scroll the screen at the pointer or a target point.",
    },
    {
      name: "desktop_type",
      description:
        "Type literal text into the currently focused app. The target app must have keyboard focus; AirDrive refuses to type into its own window. Split text longer than 2000 characters.",
      parameters: Type.Object({
        text: Type.String({ description: "Literal text to type." }),
      }),
      promptSnippet: "desktop_type: type literal text into the focused app.",
    },
    {
      name: "desktop_keys",
      description:
        "Press a key or key chord in the focused app, e.g. 'return', 'tab', 'ctrl+l', 'alt+tab', 'ctrl+shift+t'.",
      parameters: Type.Object({
        keys: Type.String({ description: "Single key or chord joined with '+' (e.g. ctrl+l, return)." }),
      }),
      promptSnippet: "desktop_keys: press one key or key chord.",
    },
    {
      name: "desktop_open",
      description:
        "Open an allow-listed Windows app, known folder, or validated http/https/mailto link (e.g. 'chrome', 'notepad', 'downloads', 'https://example.com').",
      parameters: Type.Object({
        target: Type.String({ description: "App name, folder name, or URL." }),
      }),
      promptSnippet: "desktop_open: launch an allow-listed app, folder or URL.",
    },
    {
      name: "desktop_draw",
      description:
        "Draw an annotation on the screen overlay (no OS input). Kinds: arrow (x,y to x2,y2), line (x,y to x2,y2), box/highlight (x,y,w,h), circle (x,y,r), ellipse (x,y,w,h), label/text (x,y + text), card (x,y + text), answer (text), step (x,y + text/number via label). Coordinates are screenshot pixels; use target/control_id where supported.",
      parameters: Type.Object({
        kind: Type.String({ description: "arrow|line|box|highlight|circle|ellipse|label|text|card|answer|step" }),
        target: Type.Optional(Type.String()),
        control_id: Type.Optional(Type.String()),
        n: Type.Optional(Type.Number({ description: "Step badge number 1-99 when kind=step." })),
        x: Type.Optional(Type.Number()),
        y: Type.Optional(Type.Number()),
        x2: Type.Optional(Type.Number()),
        y2: Type.Optional(Type.Number()),
        w: Type.Optional(Type.Number()),
        h: Type.Optional(Type.Number()),
        r: Type.Optional(Type.Number()),
        text: Type.Optional(Type.String({ description: "Text/label/card/answer content." })),
        label: Type.Optional(Type.String({ description: "Short label for shapes." })),
        color: Type.Optional(Type.String({ description: "Optional color name or #RRGGBB." })),
        keep: Type.Optional(Type.Boolean({ description: "Keep this drawing until cleared." })),
        id: Type.Optional(Type.String({ description: "Optional drawing id for replacement/erase." })),
      }),
      promptSnippet: "desktop_draw: draw arrows/boxes/circles/labels/answer cards over the screen.",
    },
    {
      name: "desktop_answer",
      description:
        "Show a written answer card over the screen (markdown supported: headings, lists, code, newlines). Use for questions, explanations and Guide mode answers.",
      parameters: Type.Object({
        text: Type.String({ description: "The answer markdown." }),
        x: Type.Optional(Type.Number({ description: "Optional card X position in screenshot pixels." })),
        y: Type.Optional(Type.Number({ description: "Optional card Y position in screenshot pixels." })),
      }),
      promptSnippet: "desktop_answer: display a written markdown answer card.",
    },
    {
      name: "desktop_wait",
      description: "Wait briefly for the screen or an app to settle (milliseconds, 0-10000).",
      parameters: Type.Object({
        ms: Type.Optional(Type.Number({ description: "Wait time in milliseconds (default 500, max 10000)." })),
      }),
      promptSnippet: "desktop_wait: wait briefly for the UI to settle.",
    },
    {
      name: "desktop_screenshot",
      description: "Copy the full current screen to the clipboard as a PNG image.",
      parameters: Type.Object({}),
      promptSnippet: "desktop_screenshot: copy the current screen to the clipboard.",
    },
  ];

  const customTools = toolDefs.map((def) =>
    delegatedTool({
      ...def,
      label: TOOL_LABELS[def.name] || def.name,
    })
  );
  const toolNames = toolDefs.map((d) => d.name);

  // ---------------- Pi session ----------------
  const resourceLoader = {
    getExtensions: () => ({ extensions: [], errors: [], runtime: createExtensionRuntime() }),
    getSkills: () => ({ skills: [], diagnostics: [] }),
    getPrompts: () => ({ prompts: [], diagnostics: [] }),
    getThemes: () => ({ themes: [], diagnostics: [] }),
    getAgentsFiles: () => ({ agentsFiles: [] }),
    getSystemPrompt: () => SYSTEM_PROMPT,
    getSystemPromptSource: () => undefined,
    getAppendSystemPrompt: () => [],
    getAppendSystemPromptSources: () => [],
    extendResources: () => {},
    reload: async () => {},
  };

  const settingsManager = SettingsManager.inMemory({
    compaction: { enabled: true, reserveTokens: 12000, keepRecentTokens: 16000 },
    retry: { enabled: true, maxRetries: 1 },
    steeringMode: "one-at-a-time",
    followUpMode: "one-at-a-time",
  });

  const modelRuntime = await ModelRuntime.create({ modelsPath, authPath });
  let currentModelId = initialModelId;
  const initialModel = modelRuntime.getModel(PROVIDER_ID, currentModelId);
  if (!initialModel) throw new Error(`Model ${PROVIDER_ID}/${currentModelId} not found in ${modelsPath}`);

  let session;
  let modelFallbackMessage;
  try {
    const created = await createAgentSession({
      cwd,
      agentDir,
      modelRuntime,
      model: initialModel,
      thinkingLevel: initialThinking,
      resourceLoader,
      settingsManager,
      sessionManager: SessionManager.create(cwd, sessionDir),
      customTools,
      tools: toolNames,
    });
    session = created.session;
    modelFallbackMessage = created.modelFallbackMessage;
  } catch (err) {
    throw new Error(`Pi session setup failed: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (modelFallbackMessage) console.warn(`Pi model fallback: ${modelFallbackMessage}`);

  session.subscribe((event) => {
    try {
      switch (event?.type) {
        case "agent_start":
          send({ type: "event", kind: "agent_start" });
          break;
        case "agent_settled":
          send({ type: "event", kind: "agent_settled", aborted: Boolean(event.aborted) });
          break;
        case "tool_execution_start":
          send({
            type: "event",
            kind: "tool_start",
            tool: event.toolName,
            args: summarizeArgs(event.args),
            toolCallId: event.toolCallId,
          });
          break;
        case "tool_execution_end":
          send({
            type: "event",
            kind: "tool_end",
            tool: event.toolName,
            toolCallId: event.toolCallId,
            isError: Boolean(event.isError),
            durationMs: typeof event.durationMs === "number" ? event.durationMs : null,
          });
          break;
        case "compaction_start":
          send({ type: "event", kind: "compaction_start" });
          break;
        case "compaction_end":
          send({ type: "event", kind: "compaction_end", aborted: Boolean(event.aborted) });
          break;
        case "auto_retry_start":
          send({ type: "event", kind: "retry_start", attempt: event.attempt ?? null });
          break;
        case "auto_retry_end":
          send({ type: "event", kind: "retry_end", success: Boolean(event.success) });
          break;
        case "message_end":
          if (event.message?.role === "assistant") {
            const stopReason = event.message?.stopReason || "";
            const errorMessage = event.message?.errorMessage || "";
            if (stopReason === "error" || stopReason === "aborted" || errorMessage) {
              send({
                type: "event",
                kind: "assistant_error",
                stopReason,
                message: String(errorMessage || stopReason).slice(0, 300),
              });
            }
          }
          break;
        default:
          break;
      }
    } catch (err) {
      console.error("Pi event forward failed:", err);
    }
  });

  function summarizeArgs(args) {
    try {
      const text = JSON.stringify(args ?? {});
      return text.length > 400 ? text.slice(0, 400) + "…" : text;
    } catch {
      return "";
    }
  }

  function normalizeImages(images) {
    if (!Array.isArray(images)) return undefined;
    const out = [];
    for (const img of images) {
      if (img && typeof img.data === "string" && img.data.length) {
        out.push({
          type: "image",
          data: img.data,
          mimeType: typeof img.mimeType === "string" && img.mimeType ? img.mimeType : "image/jpeg",
        });
      }
    }
    return out.length ? out : undefined;
  }

  async function applyModelAndThinking(modelId, thinkingLevel) {
    if (typeof modelId === "string" && modelId && modelId !== currentModelId) {
      const model = modelRuntime.getModel(PROVIDER_ID, modelId);
      if (!model) throw new Error(`Unknown AirDrive model ${modelId}`);
      await session.setModel(model);
      currentModelId = modelId;
    }
    const valid = new Set(["off", "minimal", "low", "medium", "high", "xhigh", "max"]);
    if (typeof thinkingLevel === "string" && valid.has(thinkingLevel)) {
      const current = session.thinkingLevel ?? "off";
      if (current !== thinkingLevel) session.setThinkingLevel(thinkingLevel);
    }
  }

  async function runPrompt(msg) {
    const runId = msg.id;
    const marker = { aborted: false };
    activeAborts.set(runId, marker);
    try {
      if (!msg || typeof msg.text !== "string" || !msg.text.trim()) throw new Error("prompt needs text");
      if (session.isStreaming) throw new Error("a task is already running");
      await applyModelAndThinking(msg.model, msg.thinkingLevel);
      await session.prompt(msg.text, {
        images: normalizeImages(msg.images),
        expandPromptTemplates: false,
        source: "rpc",
      });
      const last = String(session.getLastAssistantText() || "").trim();
      if (marker.aborted) {
        send({ type: "run_done", id: runId, ok: false, stopped: true, error: "stopped", text: last });
      } else {
        send({ type: "run_done", id: runId, ok: true, text: last });
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      const stopped = marker.aborted || /\baborted\b|\bstopped\b/i.test(message);
      send({ type: "run_done", id: runId, ok: false, stopped, error: message });
    } finally {
      activeAborts.delete(runId);
    }
  }

  async function steerPrompt(msg) {
    const id = msg.id;
    try {
      if (!msg || typeof msg.text !== "string" || !msg.text.trim()) throw new Error("steer needs text");
      if (!session.isStreaming) {
        send({ type: "steer_ack", id, ok: false, idle: true, error: "idle" });
        return;
      }
      await session.prompt(msg.text, {
        images: normalizeImages(msg.images),
        streamingBehavior: "steer",
        expandPromptTemplates: false,
        source: "rpc",
      });
      send({ type: "steer_ack", id, ok: true, idle: false });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      send({ type: "steer_ack", id, ok: false, error: message });
    }
  }

  async function abortRun(msg) {
    const id = msg.id;
    for (const marker of activeAborts.values()) marker.aborted = true;
    try {
      try {
        session.clearQueue();
      } catch {
        // queue may already be empty
      }
      await session.abort();
      send({ type: "abort_ack", id, ok: true });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      send({ type: "abort_ack", id, ok: false, error: message });
    }
  }

  let shuttingDown = false;
  async function shutdown(msg) {
    if (shuttingDown) return;
    shuttingDown = true;
    try {
      try {
        session.clearQueue();
      } catch {
        // empty
      }
      await session.abort();
    } catch {
      // ignore shutdown abort errors
    }
    try {
      session.dispose();
    } catch {
      // ignore
    }
    send({ type: "shutdown_ack", id: msg?.id ?? null, ok: true });
    // Let Node exit naturally after releasing stdin. Calling process.exit()
    // while the Windows stdin async handle is closing trips a libuv assertion.
    try {
      process.stdin.pause();
      process.stdin.destroy();
    } catch {
      // ignore
    }
  }

  function handleLine(msg) {
    if (!msg || typeof msg !== "object") return;
    switch (msg.type) {
      case "tool_result": {
        const pending = pendingTools.get(msg.id);
        if (!pending) return;
        pendingTools.delete(msg.id);
        if (msg.ok === false) pending.reject(new Error(msg.error || "tool failed"));
        else pending.resolve(msg.result || {});
        return;
      }
      case "prompt":
        void runPrompt(msg);
        return;
      case "steer":
        void steerPrompt(msg);
        return;
      case "abort":
        void abortRun(msg);
        return;
      case "shutdown":
        void shutdown(msg);
        return;
      default:
        // ignore unknown record types; keeps protocol forward-compatible
        return;
    }
  }

  const decoder = new StringDecoder("utf8");
  let inputBuffer = "";
  process.stdin.on("data", (chunk) => {
    inputBuffer += decoder.write(chunk);
    let idx;
    while ((idx = inputBuffer.indexOf("\n")) >= 0) {
      let line = inputBuffer.slice(0, idx);
      inputBuffer = inputBuffer.slice(idx + 1);
      if (line.endsWith("\r")) line = line.slice(0, -1);
      if (!line.trim()) continue;
      let msg;
      try {
        msg = JSON.parse(line);
      } catch (err) {
        console.error("Pi bridge: invalid JSON line:", err instanceof Error ? err.message : err);
        continue;
      }
      handleLine(msg);
    }
  });
  process.stdin.on("end", () => {
    if (!shuttingDown) void shutdown(null);
  });
  process.stdin.on("error", () => {
    if (!shuttingDown) void shutdown(null);
  });
  process.on("uncaughtException", (err) => {
    console.error("Pi bridge uncaught exception:", err);
    send({ type: "fatal", message: `Pi bridge crashed: ${err instanceof Error ? err.message : String(err)}` });
    setTimeout(() => process.exit(1), 20);
  });
  process.on("unhandledRejection", (err) => {
    console.error("Pi bridge unhandled rejection:", err);
  });

  send({
    type: "ready",
    sessionId: session.sessionId ?? null,
    sessionFile: session.sessionFile ?? null,
    model: currentModelId,
    thinkingLevel: session.thinkingLevel ?? initialThinking,
    tools: toolNames,
  });
} catch (err) {
  const message = err instanceof Error ? err.stack || err.message : String(err);
  console.error("Pi bridge startup failed:", message);
  send({ type: "fatal", message: `Pi bridge startup failed: ${err instanceof Error ? err.message : String(err)}` });
  process.exitCode = 1;
  setTimeout(() => process.exit(1), 50);
}
