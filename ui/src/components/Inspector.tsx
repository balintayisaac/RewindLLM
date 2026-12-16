import { useEffect } from "react";
import { fmtBits, fmtNum, fmtProb, visible } from "../heat";
import { childrenOf, useStore } from "../store";

/** Top-10 native probabilities for the selected node, plus the fork action.
 *  Bars are widths of `prob` (the model's T=1 probability, not the sampler's
 *  effective one), labels carry the exact numbers. */
export function Inspector() {
  const byId = useStore((s) => s.byId);
  const selectedId = useStore((s) => s.selectedId);
  const send = useStore((s) => s.send);
  const select = useStore((s) => s.select);
  const fork = useStore((s) => s.fork);
  const conn = useStore((s) => s.conn);
  const node = selectedId ? byId[selectedId] : undefined;

  // Escape closes the inspector: selection is the only thing it shows, so
  // clearing it is the honest "close". Only bound while something is selected.
  useEffect(() => {
    if (!selectedId) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      select(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedId, select]);

  if (!node) {
    return (
      <div className="p-4 text-sm text-stone-400">
        Select a token to inspect its distribution.
        <p className="mt-2 text-[11px] text-stone-500">
          Click a pill in the stream or a node in the graph; Tab reaches them, Enter selects. Escape closes this panel.
        </p>
      </div>
    );
  }

  const text = visible(node.token_text) || `#${node.token_id}`;
  const kids = childrenOf(byId, node.node_id);
  const maxProb = node.candidates.reduce((m, c) => (c.prob > m ? c.prob : m), 0);
  const live = conn === "live";

  return (
    <div className="flex h-full flex-col gap-3 overflow-y-auto p-4 text-sm">
      <div className="flex items-baseline justify-between gap-2">
        <div className="min-w-0">
          <div className="line-clamp-3 break-all font-mono text-base text-stone-100" title={text}>
            {text}
          </div>
        </div>
        <div className="shrink-0 text-right text-xs text-stone-400">
          step {node.step_index}
          <br />
          pos {node.pos}
        </div>
      </div>

      <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs text-stone-300">
        <dt>token id</dt>
        <dd className="text-right font-mono">{node.token_id}</dd>
        <dt>probability</dt>
        <dd className="text-right font-mono" title={node.prob.toFixed(6)}>
          {fmtProb(node.prob)}
        </dd>
        <dt>logit</dt>
        <dd className="text-right font-mono">{fmtNum(node.logit)}</dd>
        <dt>entropy</dt>
        <dd className="text-right font-mono">{fmtBits(node.entropy)}</dd>
        <dt>T / top_k</dt>
        <dd className="text-right font-mono">
          {fmtNum(node.cfg.temperature)} / {node.cfg.top_k}
        </dd>
        <dt>KV blob</dt>
        <dd className="truncate text-right font-mono text-[11px]" title={node.kv_blob_id ?? "no KV snapshot"}>
          {node.kv_blob_id ?? "none"}
        </dd>
      </dl>

      <div>
        <div className="mb-1 flex items-center justify-between text-xs uppercase tracking-wide text-stone-400">
          <span>top candidates (native, T=1)</span>
          <span role="status" aria-live="polite">
            {fork ? "forking…" : `${node.candidates.length} shown`}
          </span>
        </div>
        {node.candidates.length === 0 ? (
          <p className="text-[11px] text-stone-500">No candidates were recorded for this node.</p>
        ) : (
          <ul className="space-y-1" aria-label="candidate tokens" aria-busy={fork !== null}>
            {node.candidates.map((c) => {
              const pct = maxProb > 0 ? (c.prob / maxProb) * 100 : 0;
              const isSelf = c.token_id === node.token_id;
              const pending = fork?.nodeId === node.node_id && fork?.tokenId === c.token_id;
              const candidateText = visible(c.text) || `#${c.token_id}`;
              return (
                <li key={`${c.rank}-${c.token_id}`}>
                  <button
                    type="button"
                    data-testid="candidate"
                    disabled={fork !== null}
                    aria-busy={pending}
                    aria-label={`Fork at step ${node.step_index} with ${candidateText}, rank ${c.rank}, probability ${fmtProb(c.prob)}, logit ${fmtNum(c.logit)}`}
                    onClick={() => send("fork", { node_id: node.node_id, token_id: c.token_id })}
                    title={`Fork from step ${node.step_index} with token ${c.token_id} (p=${c.prob.toFixed(6)}, logit=${fmtNum(c.logit)})`}
                    className="group flex w-full items-center gap-2 rounded px-1 py-0.5 text-left hover:bg-stone-800 disabled:cursor-wait disabled:opacity-60 disabled:hover:bg-transparent"
                  >
                    <span className="w-4 shrink-0 text-right font-mono text-[10px] text-stone-500">{c.rank}</span>
                    <div className="relative h-4 flex-1 overflow-hidden rounded bg-stone-800">
                      <div
                        className={
                          isSelf
                            ? "h-full bg-sky-500/70"
                            : "h-full bg-stone-500/60 group-hover:bg-emerald-500/60"
                        }
                        style={{ width: `${pct}%` }}
                      />
                      <span className="absolute inset-0 truncate px-1.5 font-mono text-[11px] leading-4 text-stone-100">
                        {candidateText}
                      </span>
                    </div>
                    <span className="w-16 shrink-0 text-right font-mono text-[11px] text-stone-300">
                      {pending ? "forking…" : fmtProb(c.prob)}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
        <p className="mt-1 text-[11px] text-stone-500">
          Select a candidate to fork this branch at step {node.step_index} with that token. The highlighted bar is the
          token this node actually emitted.
        </p>
      </div>

      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => send("resume_to", { node_id: node.node_id })}
          disabled={!live}
          title={live ? "Generate from this node" : `the stream is ${conn}`}
          className="rounded bg-stone-800 px-2 py-1 text-xs text-stone-100 hover:bg-stone-700 disabled:cursor-not-allowed disabled:opacity-40"
        >
          Resume from here
        </button>
        <button
          type="button"
          onClick={() => send("rewind", { node_id: node.node_id })}
          disabled={!live}
          title={live ? "Make this the active node without generating" : `the stream is ${conn}`}
          className="rounded bg-stone-800 px-2 py-1 text-xs text-stone-100 hover:bg-stone-700 disabled:cursor-not-allowed disabled:opacity-40"
        >
          Rewind (paused)
        </button>
      </div>

      {kids.length > 0 && (
        <div className="text-xs text-stone-400">
          {kids.length} child branch{kids.length > 1 ? "es" : ""}:{" "}
          {kids.map((k) => (
            <button
              type="button"
              key={k.node_id}
              onClick={() => select(k.node_id)}
              className="mr-1 font-mono text-sky-300 hover:underline"
            >
              {k.node_id}
            </button>
          ))}
        </div>
      )}
      <div className="text-[11px] text-stone-500">
        node created at {new Date(node.created_ms).toLocaleTimeString()} ·{" "}
        {node.kv_blob_id ? "has a KV snapshot" : "no KV snapshot"}
      </div>
    </div>
  );
}
