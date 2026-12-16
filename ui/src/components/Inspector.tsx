import { useStore, childrenOf } from "../store";

/** Top-10 native probabilities for the selected node, plus the fork action.
 *  Bars are SVG widths of `prob` (the model's T=1 probability, not the
 *  sampler's effective one), labels carry the exact numbers. */
export function Inspector() {
  const byId = useStore((s) => s.byId);
  const selectedId = useStore((s) => s.selectedId);
  const send = useStore((s) => s.send);
  const select = useStore((s) => s.select);
  const node = selectedId ? byId[selectedId] : undefined;

  if (!node) {
    return <div className="p-4 text-sm text-stone-400">Click a token to inspect its distribution.</div>;
  }
  const kids = childrenOf(byId, node.node_id);
  const maxProb = node.candidates[0]?.prob ?? 1;

  return (
    <div className="flex h-full flex-col gap-3 overflow-y-auto p-4 text-sm">
      <div className="flex items-baseline justify-between">
        <div className="font-mono text-base text-stone-100">
          {node.token_text.replace(/\n/g, "⏎") || `#${node.token_id}`}
        </div>
        <div className="text-xs text-stone-400">
          step {node.step_index} · pos {node.pos}
        </div>
      </div>

      <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs text-stone-300">
        <dt>token id</dt><dd className="font-mono text-right">{node.token_id}</dd>
        <dt>probability</dt><dd className="font-mono text-right">{node.prob.toFixed(6)}</dd>
        <dt>logit</dt><dd className="font-mono text-right">{node.logit.toFixed(4)}</dd>
        <dt>entropy</dt><dd className="font-mono text-right">{node.entropy.toFixed(4)} bits</dd>
        <dt>T / top_k</dt><dd className="font-mono text-right">{node.cfg.temperature} / {node.cfg.top_k}</dd>
        <dt>KV blob</dt><dd className="font-mono text-right text-[11px]">{node.kv_blob_id ?? "none"}</dd>
      </dl>

      <div>
        <div className="mb-1 flex items-center justify-between text-xs uppercase tracking-wide text-stone-400">
          <span>top candidates (native, T=1)</span>
          <span>{node.candidates.length}</span>
        </div>
        <ul className="space-y-1">
          {node.candidates.map((c) => {
            const pct = maxProb > 0 ? (c.prob / maxProb) * 100 : 0;
            const isSelf = c.token_id === node.token_id;
            return (
              <li key={`${c.rank}-${c.token_id}`}>
                <button
                  data-testid="candidate"
                  onClick={() => send("fork", { node_id: node.node_id, token_id: c.token_id })}
                  title={`Fork from step ${node.step_index} with token ${c.token_id} (p=${c.prob.toFixed(6)})`}
                  className="group flex w-full items-center gap-2 rounded px-1 py-0.5 text-left hover:bg-stone-800"
                >
                  <span className="w-4 shrink-0 text-right font-mono text-[10px] text-stone-500">{c.rank}</span>
                  <div className="relative h-4 flex-1 overflow-hidden rounded bg-stone-800">
                    <div
                      className={isSelf ? "h-full bg-sky-500/70" : "h-full bg-stone-500/60 group-hover:bg-emerald-500/60"}
                      style={{ width: `${pct}%` }}
                    />
                    <span className="absolute inset-0 px-1.5 font-mono text-[11px] leading-4 text-stone-100">
                      {c.text.replace(/\n/g, "⏎").slice(0, 24) || `#${c.token_id}`}
                    </span>
                  </div>
                  <span className="w-16 shrink-0 text-right font-mono text-[11px] text-stone-300">
                    {c.prob.toFixed(4)}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
        <p className="mt-1 text-[11px] text-stone-500">
          Click a candidate to fork this branch at step {node.step_index} with that token.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        <button
          onClick={() => send("resume_to", { node_id: node.node_id })}
          className="rounded bg-stone-800 px-2 py-1 text-xs text-stone-100 hover:bg-stone-700"
        >
          Resume from here
        </button>
        <button
          onClick={() => send("rewind", { node_id: node.node_id })}
          className="rounded bg-stone-800 px-2 py-1 text-xs text-stone-100 hover:bg-stone-700"
        >
          Rewind (paused)
        </button>
      </div>

      {kids.length > 0 && (
        <div className="text-xs text-stone-400">
          {kids.length} child branch{kids.length > 1 ? "es" : ""}:{" "}
          {kids.map((k) => (
            <button key={k.node_id} onClick={() => select(k.node_id)} className="mr-1 font-mono text-sky-300 hover:underline">
              {k.node_id}
            </button>
          ))}
        </div>
      )}
      <div className="text-[11px] text-stone-500">
        node created at {new Date(node.created_ms).toLocaleTimeString()} · {node.kv_blob_id ? "has a KV snapshot" : "no KV snapshot"}
      </div>
    </div>
  );
}
