import { useMemo } from "react";
import { heat, visible } from "../heat";
import { useStore } from "../store";
import type { NodeWire } from "../types";

/** The active branch, root to cursor. Fork points are visible as nodes whose
 *  parent has more than one child; they are drawn in the graph, not guessed
 *  here. Clicking a pill selects it for the inspector. */
export function TokenStream() {
  const byId = useStore((s) => s.byId);
  const activeId = useStore((s) => s.activeId);
  const selectedId = useStore((s) => s.selectedId);
  const select = useStore((s) => s.select);

  const path = useMemo(() => {
    const out: NodeWire[] = [];
    let cur = activeId ? byId[activeId] : undefined;
    const seen = new Set<string>();
    while (cur && !seen.has(cur.node_id)) {
      seen.add(cur.node_id);
      out.push(cur);
      cur = cur.parent_id ? byId[cur.parent_id] : undefined;
    }
    return out.reverse();
  }, [byId, activeId]);

  if (path.length === 0) {
    return (
      <div className="p-6 text-sm text-stone-400">
        No tokens yet. Press <span className="font-semibold text-stone-200">Play</span> to generate.
      </div>
    );
  }

  return (
    <div className="flex flex-wrap gap-1 p-4 font-mono text-sm leading-6">
      {path.map((n) => {
        const { bg, fg } = heat(n.entropy);
        const selected = n.node_id === selectedId;
        return (
          <button
            key={n.node_id}
            data-testid="token"
            onClick={() => select(n.node_id)}
            style={{ backgroundColor: bg, color: fg }}
            title={`step ${n.step_index} · pos ${n.pos} · p=${n.prob.toFixed(4)} · H=${n.entropy.toFixed(3)} bits`}
            className={[
              "rounded px-1.5 py-0.5 transition hover:brightness-110",
              selected ? "ring-2 ring-white ring-offset-1 ring-offset-stone-950" : "",
              n.forced_token_id !== null ? "outline outline-2 outline-dashed outline-sky-300" : "",
            ].join(" ")}
          >
            {visible(n.token_text) || `#${n.token_id}`}
          </button>
        );
      })}
    </div>
  );
}
