import { fmtBytes } from "../heat";
import { useStore } from "../store";

const STATE_TONE: Record<string, string> = {
  new: "bg-stone-700 text-stone-200",
  running: "bg-emerald-600 text-white",
  paused: "bg-amber-500 text-stone-900",
  done: "bg-sky-600 text-white",
  error: "bg-red-600 text-white",
};

export function TopBar() {
  const session = useStore((s) => s.session);
  const runState = useStore((s) => s.runState);
  const telemetry = useStore((s) => s.telemetry);
  const detach = useStore((s) => s.detach);
  const trace = useStore((s) => s.trace);
  const closeTrace = useStore((s) => s.closeTrace);

  return (
    <header className="flex flex-wrap items-center gap-3 border-b border-stone-800 bg-stone-950/80 px-4 py-2 backdrop-blur">
      <span className="font-mono text-sm font-semibold tracking-tight text-stone-100">RewindLLM</span>
      <span className="text-[11px] uppercase tracking-widest text-stone-500">time-travel debugger</span>
      {session && (
        <>
          <span className={`rounded px-2 py-0.5 text-[11px] font-semibold ${STATE_TONE[runState] ?? "bg-stone-700"}`}>
            {runState}
          </span>
          <span className="max-w-64 truncate text-xs text-stone-400" title={session.model_desc}>
            {session.model_desc}
          </span>
          <span className="text-[11px] text-stone-500">
            capacity {session.capacity_per_branch} tok/branch · KV {session.n_ctx} cells over {session.n_seq_max} seqs
          </span>
          {telemetry && (
            <span className="text-[11px] text-stone-500">
              KV live {fmtBytes(telemetry.kv_live_bytes)} · disk {fmtBytes(telemetry.kv_disk_bytes)} ·{" "}
              {telemetry.snapshot_count} snapshots · RSS {fmtBytes(telemetry.rss_bytes)}
            </span>
          )}
          <button
            type="button"
            onClick={() => void detach()}
            title="Delete this session on the server and go back to the prompt form"
            className="ml-auto rounded bg-stone-800 px-2 py-1 text-[11px] text-stone-300 hover:bg-stone-700"
          >
            New session
          </button>
        </>
      )}
      {trace && (
        <>
          <span
            data-testid="trace-banner"
            className="rounded border border-sky-700/60 bg-sky-950/50 px-2 py-0.5 text-[11px] text-sky-200"
            title="Imported traces are replayed from their recorded fields. Nothing is generated, and no model is loaded."
          >
            read-only trace · imported {trace.nodes} nodes · no model loaded
          </span>
          <button
            type="button"
            data-testid="trace-close"
            onClick={() => void closeTrace()}
            title="Close this trace and go back to the prompt form"
            className="ml-auto rounded bg-stone-800 px-2 py-1 text-[11px] text-stone-300 hover:bg-stone-700"
          >
            Close trace
          </button>
        </>
      )}
    </header>
  );
}
