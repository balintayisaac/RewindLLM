import type { DiffWire, SessionInfo, TraceInfo, TreeWire } from "./types";

// In dev the vite proxy answers /api and strips the prefix; a production build
// is served by the engine itself, so the API is at the origin root. Override
// with VITE_API_BASE to point at a remote engine.
const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? (import.meta.env.DEV ? "/api" : "");

/** An HTTP (or transport) failure. `status === 0` means no response arrived. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(status === 0 ? detail : `${status}: ${detail}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

function transportDetail(e: unknown, timeoutMs: number): string {
  if (e instanceof DOMException && (e.name === "TimeoutError" || e.name === "AbortError")) {
    return `the request timed out after ${Math.round(timeoutMs / 1000)} s`;
  }
  if (e instanceof TypeError) {
    return `the engine did not answer (${e.message})`;
  }
  return e instanceof Error ? e.message : String(e);
}

/** The server's `detail` when it sent JSON, otherwise a short readable prefix. */
function errorDetail(status: number, statusText: string, body: string): string {
  try {
    const parsed = JSON.parse(body) as { detail?: unknown };
    if (typeof parsed.detail === "string" && parsed.detail) return parsed.detail;
  } catch {
    // Not JSON (a proxy error page, say). Fall through to the trimmed body.
  }
  const text = body.replace(/\s+/g, " ").trim();
  return text ? text.slice(0, 240) : statusText || `HTTP ${status}`;
}

async function rest<T>(path: string, init?: RequestInit, timeoutMs = 20_000): Promise<T> {
  let res: Response;
  try {
    res = await fetch(BASE + path, {
      headers: { "content-type": "application/json" },
      signal: AbortSignal.timeout(timeoutMs),
      ...init,
    });
  } catch (e) {
    throw new ApiError(0, transportDetail(e, timeoutMs));
  }
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new ApiError(res.status, errorDetail(res.status, res.statusText, body));
  }
  if (res.status === 204) return undefined as T;
  try {
    return (await res.json()) as T;
  } catch (e) {
    throw new ApiError(res.status, `the response was not JSON (${transportDetail(e, timeoutMs)})`);
  }
}

export const api = {
  /** Creating a session tokenizes and prefills the prompt, so it gets a longer leash. */
  createSession(body: {
    prompt: string;
    max_tokens?: number;
    n_ctx?: number;
    n_seq_max?: number;
    cfg?: Record<string, number>;
  }): Promise<SessionInfo> {
    return rest<SessionInfo>("/sessions", { method: "POST", body: JSON.stringify(body) }, 60_000);
  },
  tree(id: string): Promise<TreeWire> {
    return rest<TreeWire>(`/sessions/${id}/tree`);
  },
  /** Sessions live on the server; a reload can pick the one it still holds. */
  listSessions(): Promise<{ sessions: SessionInfo[] }> {
    return rest<{ sessions: SessionInfo[] }>("/sessions");
  },
  getSession(id: string): Promise<SessionInfo> {
    return rest<SessionInfo>(`/sessions/${id}`);
  },
  exportTrace(id: string, format: "json" | "sqlite") {
    return rest<{ path: string; format: string; bytes: number; rows: Record<string, number> | null }>(
      `/sessions/${id}/export`,
      { method: "POST", body: JSON.stringify({ format }) },
      60_000,
    );
  },
  deleteSession(id: string): Promise<void> {
    return rest<void>(`/sessions/${id}`, { method: "DELETE" });
  },
  /** A trace is parsed and stored without a model; an exported file is 60–300 kB. */
  importTrace(payload: unknown): Promise<TraceInfo> {
    return rest<TraceInfo>("/traces", { method: "POST", body: JSON.stringify(payload) }, 60_000);
  },
  traceTree(id: string): Promise<TreeWire> {
    return rest<TreeWire>(`/traces/${id}/tree`);
  },
  deleteTrace(id: string): Promise<void> {
    return rest<void>(`/traces/${id}`, { method: "DELETE" });
  },
  diffSession(id: string, node_a: string, node_b: string): Promise<DiffWire> {
    return rest<DiffWire>(`/sessions/${id}/diff`, {
      method: "POST",
      body: JSON.stringify({ node_a, node_b }),
    });
  },
  diffTraces(a: unknown, b: unknown, node_a?: string, node_b?: string): Promise<DiffWire> {
    return rest<DiffWire>("/diff", {
      method: "POST",
      body: JSON.stringify({ a, b, node_a, node_b }),
    });
  },
};

/**
 * Best-effort DELETE from a `pagehide` handler: a closed tab must not leave a
 * session behind, because this server serves one session at a time and the next
 * create would be refused with 409. `keepalive` lets the request outlive the
 * document; there is nothing to report if it fails.
 */
export function deleteSessionOnUnload(id: string): void {
  try {
    void fetch(`${BASE}/sessions/${id}`, { method: "DELETE", keepalive: true });
  } catch {
    // The document is going away; no notice can be shown and none is useful.
  }
}

/** ws:// or wss:// URL for a session stream, optionally resuming after seq N. */
export function streamUrl(id: string, sinceSeq = -1): string {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const basePath = BASE.startsWith("http") ? new URL(BASE).pathname : BASE;
  const since = Number.isFinite(sinceSeq) && sinceSeq >= 0 ? `?since_seq=${sinceSeq}` : "";
  return `${proto}//${location.host}${basePath}/sessions/${id}/stream${since}`;
}
