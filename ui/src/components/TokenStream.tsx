import { useEffect, useMemo, useRef } from "react";
import { fmtBits, fmtProb, heat, visible } from "../heat";
import { useStore } from "../store";
import type { NodeWire } from "../types";

/** The active branch, root to cursor. Fork points are visible as nodes whose
 *  parent has more than one child; they are drawn in the graph, not guessed
 *  here. Clicking (or Enter/Space on) a pill selects it for the inspector. */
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

  const endRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "nearest" });
  }, [path.length]);

  if (path.length === 0) {
    return (
      <div className="p-6 text-sm text-stone-400">
        No tokens yet. Press <span className="font-semibold text-stone-200">Play</span> to generate.
      </div>
    );
  }

  return (
    <div role="list" aria-label="active branch tokens" className="flex flex-wrap gap-1 p-4 font-mono text-sm leading-6">
      {path.map((n) => {
        const { bg, fg } = heat(n.entropy);
        const selected = n.node_id === selectedId;
        const text = visible(n.token_text) || `#${n.token_id}`;
        return (
          <div role="listitem" key={n.node_id} className="max-w-full">
            <button
              type="button"
              data-testid="token"
              aria-pressed={selected}
              aria-label={`token ${text}, step ${n.step_index}, ${fmtProb(n.prob)}, entropy ${fmtBits(n.entropy)}`}
              onClick={() => select(n.node_id)}
              style={{ backgroundColor: bg, color: fg }}
              title={`${text} · step ${n.step_index} · pos ${n.pos} · p=${fmtProb(n.prob)} · H=${fmtBits(n.entropy)}`}
              className={[
                "block max-w-44 truncate rounded px-1.5 py-0.5 transition hover:brightness-110",
                selected ? "ring-2 ring-white ring-offset-1 ring-offset-stone-950" : "",
                n.forced_token_id !== null ? "outline-2 outline-dashed outline-sky-300" : "",
              ].join(" ")}
            >
              {text}
            </button>
          </div>
        );
      })}
      <div ref={endRef} aria-hidden="true" />
    </div>
  );
}
