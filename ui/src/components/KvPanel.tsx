import { useState } from "react";
import { fmtBytes, fmtNum } from "../heat";
import { useStore } from "../store";

function ms(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return v < 1 ? `${fmtNum(v, 3)} ms` : `${fmtNum(v, 1)} ms`;
}

/** KV accounting: what a token costs, what the cache may hold, and what the last calls took. */
export default function KvPanel() {
  const telemetry = useStore((s) => s.telemetry);
  const [open, setOpen] = useState(false);
  if (!telemetry) return null;
  const t = telemetry;
  const bpt = t.kv_bytes_per_token ?? 0;
  const total = t.kv_total_bytes ?? 0;
  const budget = t.kv_budget_bytes ?? 0;
  const used = total > 0 ? Math.min(100, (t.kv_live_bytes / total) * 100) : 0;
  return (
    <section aria-label="KV cache accounting" className="border-b border-stone-800 bg-stone-950/60 px-4 py-1 text-[11px] text-stone-400">
      <div className="flex flex-wrap items-center gap-2">
        <span className="uppercase tracking-widest text-stone-500">KV cache</span>
        <span data-testid="kv-bpt">{fmtBytes(bpt)}/token</span>
        <span>·</span>
        <span data-testid="kv-total">{fmtBytes(total)} capacity</span>
        <span>·</span>
        <span data-testid="kv-live">{fmtBytes(t.kv_live_bytes)} live</span>
        <span>·</span>
        <span data-testid="kv-disk">{fmtBytes(t.kv_disk_bytes)} on disk</span>
        <span>·</span>
        <span data-testid="kv-snapshots">{t.snapshot_count} snapshots</span>
        <button
          type="button"
          data-testid="kv-toggle"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
          className="ml-auto rounded bg-stone-800 px-2 py-0.5 text-stone-300 hover:bg-stone-700"
        >
          {open ? "Hide accounting" : "Accounting"}
        </button>
      </div>
      {open && (
        <dl data-testid="kv-panel" className="mt-1 grid grid-cols-2 gap-x-6 gap-y-0.5 sm:grid-cols-3">
          <div className="flex justify-between gap-2"><dt className="text-stone-500">bytes per token</dt><dd>{fmtBytes(bpt)}</dd></div>
          <div className="flex justify-between gap-2"><dt className="text-stone-500">capacity (bpt × n_ctx)</dt><dd>{fmtBytes(total)}</dd></div>
          <div className="flex justify-between gap-2"><dt className="text-stone-500">snapshot budget</dt><dd>{fmtBytes(budget)}</dd></div>
          <div className="flex justify-between gap-2"><dt className="text-stone-500">budget used</dt><dd>{fmtNum(used, 1)}%</dd></div>
          <div className="flex justify-between gap-2"><dt className="text-stone-500">last step</dt><dd>{ms(t.last_step_ms)}</dd></div>
          <div className="flex justify-between gap-2"><dt className="text-stone-500">last fork / resume</dt><dd>{ms(t.last_restore_ms)}</dd></div>
          <div className="flex justify-between gap-2"><dt className="text-stone-500">process RSS</dt><dd>{fmtBytes(t.rss_bytes)}</dd></div>
        </dl>
      )}
      {open && (
        <p className="mt-1 text-stone-500">
          Measured in this session, not estimated: a step decodes one token, a fork or resume restores
          cached cells and re-decodes one. Snapshots are raw KV payloads; LZ4 framing saves no size.
        </p>
      )}
    </section>
  );
}
