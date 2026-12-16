import type { SessionInfo, TreeWire, NodeWire } from "./types";

// In dev the vite proxy answers /api and strips the prefix; a production build
// is served by the engine itself, so the API is at the origin root. Override
// with VITE_API_BASE to point at a remote engine.
const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? (import.meta.env.DEV ? "/api" : "");

async function rest<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(BASE + path, {
    headers: { "content-type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`${res.status} ${res.statusText}${body ? `: ${body}` : ""}`);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  createSession(body: {
    prompt: string;
    max_tokens?: number;
    n_ctx?: number;
    n_seq_max?: number;
    cfg?: Record<string, number>;
  }): Promise<SessionInfo> {
    return rest<SessionInfo>("/sessions", { method: "POST", body: JSON.stringify(body) });
  },
  listSessions(): Promise<SessionInfo[]> {
    return rest<SessionInfo[]>("/sessions");
  },
  tree(id: string): Promise<TreeWire> {
    return rest<TreeWire>(`/sessions/${id}/tree`);
  },
  node(id: string, nodeId: string): Promise<NodeWire> {
    return rest<NodeWire>(`/sessions/${id}/nodes/${nodeId}`);
  },
  exportTrace(id: string, format: "json" | "sqlite") {
    return rest<{ path: string; format: string; bytes: number; rows: Record<string, number> | null }>(
      `/sessions/${id}/export`,
      { method: "POST", body: JSON.stringify({ format }) },
    );
  },
  deleteSession(id: string): Promise<void> {
    return rest<void>(`/sessions/${id}`, { method: "DELETE" });
  },
  healthz() {
    return rest<{ ok: boolean; model_desc: string; sessions: number; ram_available_bytes: number }>(
      "/healthz",
    );
  },
};

/** ws:// or wss:// URL for a session stream, optionally resuming after seq N. */
export function streamUrl(id: string, sinceSeq = -1): string {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const basePath = BASE.startsWith("http") ? new URL(BASE).pathname : BASE;
  const suffix = sinceSeq >= 0 ? `?since_seq=${sinceSeq}` : "";
  return `${proto}//${location.host}${basePath}/sessions/${id}/stream${suffix}`;
}
