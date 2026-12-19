import { create } from "zustand";
import { api, ApiError, streamUrl } from "./api";
import { fmtBytes } from "./heat";
import type { Command, NodeWire, SessionInfo, Telemetry, DiffWire, TraceInfo, TreeWire, WireEvent } from "./types";

type Conn = "idle" | "connecting" | "live" | "retrying" | "closed";
export type Severity = "info" | "warn" | "error";
type NoticeTag = "transport" | "create" | "command" | "export" | "engine" | "resync" | "detach" | "trace" | "diff";

/**
 * One user-visible message. Every failure path in this module ends here: a
 * network error, a socket close, a rejected command and an engine error frame
 * all become a notice that the UI renders and the user can dismiss.
 */
interface Notice {
  id: number;
  tag: NoticeTag;
  severity: Severity;
  title: string;
  detail?: string;
}

/** The fork the user asked for and has not seen a node for yet. */
interface PendingFork {
  nodeId: string;
  tokenId: number;
}

interface State {
  session: SessionInfo | null;
  byId: Record<string, NodeWire>;
  activeId: string | null;
  selectedId: string | null;
  /** True until the user picks a node: while true the inspector follows new tokens. */
  follow: boolean;
  runState: string;
  lastSeq: number;
  telemetry: Telemetry | null;
  creating: boolean;
  exporting: "json" | "sqlite" | null;
  fork: PendingFork | null;
  conn: Conn;
  notices: Notice[];
  /** An imported trace replayed read-only: no websocket, no model, no commands. */
  trace: TraceInfo | null;
  /** The imported payload, kept so two of its nodes can be diffed via POST /diff. */
  tracePayload: TreeWire | null;
  /** The comparison currently shown in the inspector, if any. */
  diff: DiffWire | null;
  diffWith: string | null;

  create: (prompt: string, maxTokens: number) => Promise<void>;
  openTrace: (file: File) => Promise<void>;
  closeTrace: () => Promise<void>;
  compareWith: (otherId: string) => Promise<void>;
  clearDiff: () => void;
  attach: (id: string) => void;
  detach: () => Promise<void>;
  send: (op: string, extra?: Partial<Command>) => void;
  select: (id: string | null) => void;
  apply: (ev: WireEvent) => void;
  exportTrace: (format: "json" | "sqlite") => Promise<void>;
  resync: () => Promise<void>;
  /** After a reload: adopt the session the server still holds, if there is exactly one. */
  reattach: () => Promise<boolean>;
}

// Wire shapes as they arrive. Everything is optional because a malformed frame
// must degrade to a notice, not a crash.
type NodeFrame = WireEvent & { node?: NodeWire };
type StateFrame = WireEvent & { state?: unknown; active_node_id?: unknown };
type TreeFrame = WireEvent & { tree?: TreeWire };
type TelemetryFrame = WireEvent & Telemetry;
type ErrorFrame = WireEvent & { message?: unknown; kind?: unknown };
type ResyncFrame = WireEvent & { reason?: unknown; oldest_seq?: unknown };
type ExportFrame = WireEvent & { path?: unknown; format?: unknown; rows?: unknown };

// Transport lives outside the store: one socket per page, reconnecting with
// ?since_seq=lastSeq so a dropped frame is never silently lost.
let socket: WebSocket | null = null;
let retry: number | null = null;
let intentional = false;
/** Bumped on every attach/detach so a superseded socket's handlers go quiet. */
let socketGen = 0;
let attempts = 0;
/** The DELETE issued by "New session"; create() waits for it (max_sessions is 1). */
let ending: Promise<void> | null = null;
let forkTimer: number | null = null;
let noticeSeq = 0;

const MAX_NOTICES = 4;
const FORK_PENDING_MS = 2500;
/** The server closes with 1008 when it does not know the session: retrying cannot help. */
const CLOSE_UNKNOWN_SESSION = 1008;

function clearForkTimer(): void {
  if (forkTimer !== null) {
    window.clearTimeout(forkTimer);
    forkTimer = null;
  }
}

function rebuild(nodes: NodeWire[]): Record<string, NodeWire> {
  const byId: Record<string, NodeWire> = {};
  for (const n of nodes) byId[n.node_id] = n;
  return byId;
}

/** A frame's seq, or null when the frame carries none (the resync frame does not). */
function seqOf(ev: WireEvent): number | null {
  const raw = (ev as { seq?: unknown }).seq;
  return typeof raw === "number" && Number.isFinite(raw) ? raw : null;
}

function describe(e: unknown): string {
  if (e instanceof ApiError) return e.detail;
  if (e instanceof Error) return e.message;
  return String(e);
}

/** Turn a failed POST /sessions into something the user can act on. */
function createFailure(e: unknown): { title: string; detail: string } {
  if (e instanceof ApiError) {
    if (e.status === 0) {
      return {
        title: "Could not reach the engine",
        detail: `${e.detail}. Check that the server is running, then try again.`,
      };
    }
    if (e.status === 409) {
      return {
        title: "The server already has a session",
        detail: `${e.detail}. Close any other RewindLLM tab, or restart the server, then try again.`,
      };
    }
    if (e.status === 400) {
      return { title: "The server rejected this prompt", detail: e.detail };
    }
    if (e.status >= 500) {
      return {
        title: "The server could not create a session",
        detail: `${e.detail}. If the model file is missing, scripts/fetch_model.sh downloads it.`,
      };
    }
    return { title: `Session creation failed (${e.status})`, detail: e.detail };
  }
  return { title: "Could not create a session", detail: describe(e) };
}

export const useStore = create<State>()((set, get) => ({
  session: null,
  byId: {},
  activeId: null,
  selectedId: null,
  follow: true,
  runState: "new",
  lastSeq: -1,
  telemetry: null,
  creating: false,
  exporting: null,
  fork: null,
  conn: "idle",
  notices: [],
  trace: null,
  tracePayload: null,
  diff: null,
  diffWith: null,

  async create(prompt, maxTokens) {
    if (get().creating) return;
    set({ creating: true });
    clearNotices("create");
    try {
      // A detach whose DELETE is still in flight would make this POST a 409.
      if (get().session) await get().detach();
      if (get().trace) await get().closeTrace();
      await ending;
      const session = await api.createSession({
        prompt,
        max_tokens: maxTokens,
        cfg: { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, seed: 7 },
      });
      set({
        session,
        runState: session.state,
        byId: {},
        activeId: null,
        selectedId: null,
        follow: true,
        lastSeq: -1,
        telemetry: null,
        fork: null,
        exporting: null,
      });
      get().attach(session.session_id);
      await get().resync();
    } catch (e) {
      const failure = createFailure(e);
      notify("create", "error", failure.title, failure.detail);
    } finally {
      set({ creating: false });
    }
  },

  attach(id) {
    intentional = false;
    const gen = ++socketGen;
    if (retry !== null) {
      window.clearTimeout(retry);
      retry = null;
    }
    if (socket) {
      socket.onopen = socket.onmessage = socket.onerror = socket.onclose = null;
      socket.close();
    }
    set({ conn: "connecting" });
    let ws: WebSocket;
    try {
      ws = new WebSocket(streamUrl(id, get().lastSeq));
    } catch (e) {
      set({ conn: "closed" });
      notify("transport", "error", "Could not open the event stream", describe(e));
      return;
    }
    socket = ws;
    ws.onopen = () => {
      if (gen !== socketGen) return;
      attempts = 0;
      set({ conn: "live" });
      clearNotices("transport"); // a reconnect resolved whatever the banner was about
    };
    ws.onmessage = (msg) => {
      if (gen !== socketGen) return;
      let ev: WireEvent;
      try {
        ev = JSON.parse(String(msg.data)) as WireEvent;
      } catch (e) {
        notify("transport", "error", "Unreadable event frame", `${describe(e)} — the stream is still open.`);
        return;
      }
      get().apply(ev);
    };
    // A WebSocket error is always followed by close, which knows the code and
    // can say something specific. Reporting here would only add noise.
    ws.onerror = () => undefined;
    ws.onclose = (ev) => {
      if (gen !== socketGen) return;
      socket = null;
      if (intentional || !get().session) {
        set({ conn: "closed" });
        return;
      }
      if (ev.code === CLOSE_UNKNOWN_SESSION) {
        // seen on reconnect after the session was deleted, or after a bad since_seq
        set({ conn: "closed" });
        notify(
          "transport",
          "error",
          "The server no longer has this session",
          `it closed the stream with code 1008${ev.reason ? ` (${ev.reason})` : ""}. The session was deleted or the engine restarted — create a new session.`,
        );
        return;
      }
      attempts += 1;
      set({ conn: "retrying" });
      const delay = Math.min(4000, 500 * 2 ** Math.min(attempts - 1, 3));
      notify(
        "transport",
        "warn",
        "Stream disconnected — reconnecting",
        `socket closed with code ${ev.code}${ev.reason ? ` (${ev.reason})` : ""}; buffered events resume from seq ${get().lastSeq}. If this persists, check that the engine is running.`,
      );
      retry = window.setTimeout(() => {
        retry = null;
        const s = get().session;
        if (s) get().attach(s.session_id);
      }, delay);
    };
  },

  async reattach() {
    if (get().session || get().trace || get().creating) return false;
    try {
      const { sessions } = await api.listSessions();
      if (sessions.length !== 1) return false;
      const info = await api.getSession(sessions[0].session_id);
      if (get().session || get().trace) return false;
      set({
        session: info,
        runState: info.state,
        byId: {},
        activeId: null,
        selectedId: null,
        follow: true,
        lastSeq: -1,
        telemetry: null,
        fork: null,
        exporting: null,
        conn: "connecting",
      });
      get().attach(info.session_id);
      await get().resync();
      return true;
    } catch {
      return false;
    }
  },

  async detach() {
    const s = get().session;
    intentional = true;
    if (retry !== null) {
      window.clearTimeout(retry);
      retry = null;
    }
    attempts = 0;
    socketGen += 1;
    const old = socket;
    socket = null;
    if (old) {
      old.onopen = old.onmessage = old.onerror = old.onclose = null;
      old.close();
    }
    clearForkTimer();
    clearNotices("transport");
    set({
      session: null,
      byId: {},
      activeId: null,
      selectedId: null,
      follow: true,
      runState: "new",
      lastSeq: -1,
      telemetry: null,
      fork: null,
      exporting: null,
      conn: "closed",
      diff: null,
      diffWith: null,
    });
    if (!s) return;
    // The server serves one session at a time, so a client-side detach that
    // leaves the actor alive makes the next create fail with 409.
    const done = (async () => {
      try {
        await api.deleteSession(s.session_id);
      } catch (e) {
        // Already gone (another client, or a pagehide delete that won): nothing to say.
        if (e instanceof ApiError && e.status === 404) return;
        notify(
          "detach",
          "warn",
          "The server still holds the old session",
          `${describe(e)} — creating another session will be refused until it is gone (session ${s.session_id}). Restart the engine to clear it.`,
        );
      }
    })();
    ending = done;
    try {
      await done;
    } finally {
      if (ending === done) ending = null;
    }
  },

  send(op, extra) {
    const ws = socket;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      notify(
        "command",
        "error",
        `Command "${op}" was not sent`,
        `the event stream is ${get().conn}; it reconnects automatically — retry once it is live.`,
      );
      return;
    }
    if (op === "fork" && typeof extra?.node_id === "string" && typeof extra.token_id === "number") {
      set({ fork: { nodeId: extra.node_id, tokenId: extra.token_id } });
      clearForkTimer();
      forkTimer = window.setTimeout(() => {
        forkTimer = null;
        if (!get().fork) return;
        set({ fork: null });
        notify(
          "command",
          "warn",
          "The fork has not come back",
          `no forked node arrived within ${FORK_PENDING_MS / 1000} s. The stream is still live — retry, or read the engine error above.`,
        );
      }, FORK_PENDING_MS);
    }
    try {
      ws.send(JSON.stringify({ op, ...extra }));
    } catch (e) {
      clearForkTimer();
      set({ fork: null });
      notify("command", "error", `Command "${op}" failed to send`, describe(e));
    }
  },

  select(id) {
    // Any explicit pick — including Escape's null — stops the inspector from
    // jumping to the next generated token.
    set({ selectedId: id, follow: false, diff: null, diffWith: null });
  },

  apply(ev) {
    const last = get().lastSeq;
    const seq = seqOf(ev);
    // A replayed frame must not move the cursor or duplicate a node. Error and
    // resync frames are exempt: the server stamps them with the seq it has
    // already applied, and dropping them would swallow the explanation.
    if (seq !== null && seq < last && ev.type !== "error" && ev.type !== "resync") return;

    const next: Partial<State> = {};
    if (seq !== null && seq > last) next.lastSeq = seq;

    switch (ev.type) {
      case "node": {
        const node = (ev as NodeFrame).node;
        if (!node || typeof node.node_id !== "string") {
          notify("engine", "warn", "Discarded a malformed node frame", "the frame had no node_id.");
          break;
        }
        const fork = get().fork;
        next.byId = { ...get().byId, [node.node_id]: node };
        // The inspector follows the stream until the user picks a node.
        if (get().follow) next.selectedId = node.node_id;
        // A node that extends the active path moves the cursor with it, so the token
        // stream grows token by token. Without this the stream only redraws when a
        // state/tree event arrives — i.e. the user sees nothing until generation ends.
        // A node on another branch (parent !== active) must not steal the cursor.
        const cur = get().activeId;
        if (cur === null || !get().byId[cur] || node.parent_id === cur) {
          next.activeId = node.node_id;
        }
        if (fork && node.parent_id === fork.nodeId && node.token_id === fork.tokenId) {
          next.fork = null;
          clearForkTimer();
        }
        break;
      }
      case "state": {
        const e = ev as StateFrame;
        if (typeof e.state === "string") next.runState = e.state;
        // An explicit null means "no active node". A node id we have no node for
        // is a frame that arrived ahead of its node (or a gap): keep the cursor
        // where it is and let the tree resync settle it.
        const active = typeof e.active_node_id === "string" ? e.active_node_id : null;
        if (active === null || get().byId[active]) next.activeId = active;
        if (get().fork) {
          next.fork = null;
          clearForkTimer();
        }
        break;
      }
      case "tree": {
        const tree = (ev as TreeFrame).tree;
        if (!tree || !Array.isArray(tree.nodes)) {
          notify("engine", "warn", "Discarded a malformed tree frame", "the frame had no node list.");
          break;
        }
        const byId = rebuild(tree.nodes);
        const selected = get().selectedId;
        next.byId = byId;
        next.activeId =
          typeof tree.active_node_id === "string" && byId[tree.active_node_id] ? tree.active_node_id : null;
        next.selectedId = selected && byId[selected] ? selected : null;
        break;
      }
      case "telemetry": {
        const t = ev as TelemetryFrame;
        next.telemetry = {
          rss_bytes: t.rss_bytes,
          kv_live_bytes: t.kv_live_bytes,
          kv_disk_bytes: t.kv_disk_bytes,
          snapshot_count: t.snapshot_count,
          kv_bytes_per_token: t.kv_bytes_per_token,
          kv_total_bytes: t.kv_total_bytes,
          kv_budget_bytes: t.kv_budget_bytes,
          last_restore_ms: t.last_restore_ms,
          last_step_ms: t.last_step_ms,
        };
        break;
      }
      case "done": {
        next.runState = "done";
        if (get().fork) {
          next.fork = null;
          clearForkTimer();
        }
        break;
      }
      case "error": {
        const e = ev as ErrorFrame;
        const kind = typeof e.kind === "string" && e.kind ? e.kind : "Error";
        const message = typeof e.message === "string" && e.message ? e.message : "the frame carried no message.";
        notify("engine", "error", `Engine error (${kind})`, message);
        break;
      }
      case "resync": {
        const r = ev as ResyncFrame;
        const reason = typeof r.reason === "string" ? r.reason : "buffer miss";
        const oldest = typeof r.oldest_seq === "number" ? `, oldest buffered seq ${r.oldest_seq}` : "";
        notify(
          "resync",
          "warn",
          "Stream gap — reloading the tree",
          `the server could not replay everything (${reason}${oldest}), so the branch is re-fetched from /tree instead of being silently gapped.`,
        );
        void get().resync();
        break;
      }
      case "export": {
        // The REST response already reports an export this tab asked for; this is
        // the same event echoed on the stream, or an export from another client.
        const e = ev as ExportFrame;
        const path = typeof e.path === "string" ? e.path : "unknown path";
        const format = typeof e.format === "string" ? e.format : "trace";
        const already = get().notices.some((n) => n.tag === "export" && n.detail?.startsWith(path));
        if (get().exporting || already) break;
        notify("export", "info", `Exported ${format}`, path);
        break;
      }
    }
    if (Object.keys(next).length > 0) set(next);
  },

  async resync() {
    const s = get().session;
    if (!s) return;
    try {
      const tree = await api.tree(s.session_id);
      const byId = rebuild(tree.nodes);
      const active = tree.active_node_id && byId[tree.active_node_id] ? tree.active_node_id : null;
      const selected = get().selectedId;
      set({
        byId,
        activeId: active,
        // A resync can remove nodes (rewind prunes, the fork moved); a selection
        // that no longer exists must not survive as a stale id.
        selectedId: selected && byId[selected] ? selected : null,
      });
    } catch (e) {
      notify("resync", "error", "Could not reload the tree", `${describe(e)} — the token stream may be incomplete.`);
    }
  },

  async exportTrace(format) {
    const s = get().session;
    if (!s || get().exporting) return;
    set({ exporting: format });
    try {
      const res = await api.exportTrace(s.session_id, format);
      const rows = res.rows ? Object.entries(res.rows).map(([k, v]) => `${v} ${k}`).join(", ") : "";
      notify(
        "export",
        "info",
        `Exported ${res.format}`,
        `${res.path} · ${fmtBytes(res.bytes)}${rows ? ` · ${rows}` : ""}`,
      );
    } catch (e) {
      notify("export", "error", `Export to ${format} failed`, describe(e));
    } finally {
      if (get().exporting) set({ exporting: null });
    }
  },

  async openTrace(file) {
    clearNotices("trace");
    let payload: unknown;
    try {
      payload = JSON.parse(await file.text());
    } catch (e) {
      notify("trace", "error", "That file is not a trace", `${file.name}: ${describe(e)}`);
      return;
    }
    try {
      if (get().session) await get().detach();
      if (get().trace) await get().closeTrace();
      const info = await api.importTrace(payload);
      const tree = await api.traceTree(info.trace_id);
      const byId = rebuild(tree.nodes);
      const focus =
        (tree.active_node_id && byId[tree.active_node_id] ? tree.active_node_id : null) ?? tree.nodes[0]?.node_id ?? null;
      set({
        trace: info,
        tracePayload: tree,
        session: null,
        byId,
        activeId: focus,
        selectedId: focus,
        follow: false,
        runState: "trace",
        lastSeq: -1,
        telemetry: null,
        fork: null,
        exporting: null,
        conn: "closed",
        diff: null,
        diffWith: null,
      });
      notify("trace", "info", `Opened ${file.name}`, `${info.nodes} nodes · ${info.tips.length} tip${info.tips.length === 1 ? "" : "s"} · read-only`);
    } catch (e) {
      notify("trace", "error", "Could not open that trace", describe(e));
    }
  },

  async closeTrace() {
    const t = get().trace;
    set({
      trace: null,
      tracePayload: null,
      byId: {},
      activeId: null,
      selectedId: null,
      follow: true,
      runState: "new",
      conn: "idle",
      diff: null,
      diffWith: null,
    });
    if (t) {
      try {
        await api.deleteTrace(t.trace_id);
      } catch {
        // The server keeps at most 8 traces and evicts the oldest; a leftover is harmless.
      }
    }
  },

  async compareWith(otherId) {
    const selected = get().selectedId;
    if (!selected || selected === otherId) return;
    const s = get().session;
    const payload = get().tracePayload;
    try {
      const diff = s
        ? await api.diffSession(s.session_id, selected, otherId)
        : await api.diffTraces(payload, payload, selected, otherId);
      set({ diff, diffWith: otherId });
    } catch (e) {
      notify("diff", "error", "Could not compare those branches", describe(e));
    }
  },

  clearDiff() {
    set({ diff: null, diffWith: null });
  },
}));

/** Add a notice, coalescing an identical one so a retry loop cannot flood the UI. */
function notify(tag: NoticeTag, severity: Severity, title: string, detail?: string): void {
  const notices = useStore.getState().notices;
  if (notices.some((n) => n.tag === tag && n.title === title && n.detail === detail)) return;
  const notice: Notice = { id: ++noticeSeq, tag, severity, title, detail };
  useStore.setState({ notices: [...notices, notice].slice(-MAX_NOTICES) });
}

export function dismissNotice(id: number): void {
  useStore.setState({ notices: useStore.getState().notices.filter((n) => n.id !== id) });
}

function clearNotices(tag: NoticeTag): void {
  useStore.setState({ notices: useStore.getState().notices.filter((n) => n.tag !== tag) });
}

export function childrenOf(byId: Record<string, NodeWire>, id: string): NodeWire[] {
  return Object.values(byId).filter((n) => n.parent_id === id);
}

// A closed tab cannot call detach(); the session would otherwise stay alive and
// the server would refuse the next create. keepalive survives the unload.
if (typeof window !== "undefined") {
  // A reload adopts the server session (reattach), so pagehide must not delete it.

}
