import { create } from "zustand";
import { api, streamUrl } from "./api";
import type { Command, NodeWire, SessionInfo, Telemetry, TreeWire, WireEvent } from "./types";

type Conn = "idle" | "connecting" | "live" | "retrying" | "closed";

interface State {
  session: SessionInfo | null;
  byId: Record<string, NodeWire>;
  order: string[]; // insertion order, the tree's own order
  activeId: string | null;
  selectedId: string | null;
  runState: string;
  lastSeq: number;
  telemetry: Telemetry | null;
  error: string | null;
  busy: boolean;
  conn: Conn;
  exportInfo: string | null;

  create: (prompt: string, maxTokens: number) => Promise<void>;
  attach: (id: string) => void;
  detach: () => void;
  send: (op: string, extra?: Partial<Command>) => void;
  select: (id: string | null) => void;
  apply: (ev: WireEvent) => void;
  exportTrace: (format: "json" | "sqlite") => Promise<void>;
  resync: () => Promise<void>;
}

// Transport lives outside the store: one socket per page, reconnecting with
// ?since_seq=lastSeq so a dropped frame is never silently lost.
let socket: WebSocket | null = null;
let retry: number | null = null;
let intentional = false;

function rebuild(nodes: NodeWire[]): { byId: Record<string, NodeWire>; order: string[] } {
  const byId: Record<string, NodeWire> = {};
  const order: string[] = [];
  for (const n of nodes) {
    byId[n.node_id] = n;
    order.push(n.node_id);
  }
  return { byId, order };
}

export const useStore = create<State>()((set, get) => ({
  session: null,
  byId: {},
  order: [],
  activeId: null,
  selectedId: null,
  runState: "new",
  lastSeq: -1,
  telemetry: null,
  error: null,
  busy: false,
  conn: "idle",
  exportInfo: null,

  async create(prompt, maxTokens) {
    set({ busy: true, error: null });
    try {
      const session = await api.createSession({
        prompt,
        max_tokens: maxTokens,
        cfg: { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, seed: 7 },
      });
      set({
        session,
        runState: session.state,
        byId: {},
        order: [],
        activeId: null,
        selectedId: null,
        lastSeq: -1,
        telemetry: null,
        busy: false,
        exportInfo: null,
      });
      get().attach(session.session_id);
      await get().resync();
    } catch (e) {
      set({ busy: false, error: String(e) });
    }
  },

  attach(id) {
    intentional = false;
    if (retry !== null) window.clearTimeout(retry);
    if (socket) {
      socket.onclose = null;
      socket.close();
    }
    set({ conn: "connecting" });
    const ws = new WebSocket(streamUrl(id, get().lastSeq));
    socket = ws;
    ws.onopen = () => set({ conn: "live", error: null });
    ws.onmessage = (msg) => {
      try {
        get().apply(JSON.parse(msg.data as string) as WireEvent);
      } catch (e) {
        set({ error: `bad frame: ${String(e)}` });
      }
    };
    ws.onerror = () => set({ error: "websocket error" });
    ws.onclose = () => {
      socket = null;
      if (intentional || !get().session) {
        set({ conn: "closed" });
        return;
      }
      set({ conn: "retrying" });
      retry = window.setTimeout(() => {
        const s = get().session;
        if (s) get().attach(s.session_id);
      }, 500);
    };
  },

  detach() {
    intentional = true;
    if (retry !== null) window.clearTimeout(retry);
    retry = null;
    socket?.close();
    socket = null;
    set({ conn: "closed", session: null });
  },

  send(op, extra) {
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      set({ error: `command ${op} dropped: stream is not open` });
      return;
    }
    socket.send(JSON.stringify({ op, ...extra }));
  },

  select(id) {
    set({ selectedId: id });
  },

  apply(ev) {
    const next: Partial<State> = { lastSeq: Math.max(get().lastSeq, ev.seq) };
    switch (ev.type) {
      case "node": {
        const node = (ev as unknown as { node: NodeWire }).node;
        next.byId = { ...get().byId, [node.node_id]: node };
        if (!get().byId[node.node_id]) next.order = [...get().order, node.node_id];
        if (get().selectedId === null) next.selectedId = node.node_id;
        // A node that extends the active path moves the cursor with it, so the token
        // stream grows token by token. Without this the stream only redraws when a
        // state/tree event arrives — i.e. the user sees nothing until generation ends.
        // A node on another branch (parent !== active) must not steal the cursor.
        if (get().activeId === null || node.parent_id === get().activeId) {
          next.activeId = node.node_id;
        }
        break;
      }
      case "state": {
        const e = ev as unknown as { state: string; active_node_id: string | null };
        next.runState = e.state;
        if (e.active_node_id) next.activeId = e.active_node_id;
        break;
      }
      case "tree": {
        const tree = (ev as unknown as { tree: TreeWire }).tree;
        const rebuilt = rebuild(tree.nodes);
        next.byId = rebuilt.byId;
        next.order = rebuilt.order;
        next.activeId = tree.active_node_id;
        break;
      }
      case "telemetry": {
        next.telemetry = ev as unknown as Telemetry;
        break;
      }
      case "done": {
        next.runState = "done";
        break;
      }
      case "error": {
        next.error = String((ev as unknown as { message: string }).message);
        break;
      }
      case "resync": {
        void get().resync();
        break;
      }
      case "export": {
        const e = ev as unknown as { path: string; format: string };
        next.exportInfo = `${e.format} -> ${e.path}`;
        break;
      }
    }
    set(next);
  },

  async resync() {
    const s = get().session;
    if (!s) return;
    try {
      const tree = await api.tree(s.session_id);
      const rebuilt = rebuild(tree.nodes);
      set({
        byId: rebuilt.byId,
        order: rebuilt.order,
        activeId: tree.active_node_id,
        error: null,
      });
    } catch (e) {
      set({ error: String(e) });
    }
  },

  async exportTrace(format) {
    const s = get().session;
    if (!s) return;
    try {
      const res = await api.exportTrace(s.session_id, format);
      set({ exportInfo: `${res.format} -> ${res.path} (${res.bytes} B)` });
    } catch (e) {
      set({ error: String(e) });
    }
  },
}));

export function childrenOf(byId: Record<string, NodeWire>, id: string): NodeWire[] {
  return Object.values(byId).filter((n) => n.parent_id === id);
}
