import { useMemo } from "react";
import { useStore } from "../store";
import type { NodeWire } from "../types";

const DX = 26;
const DY = 28;

interface Placed {
  node: NodeWire;
  x: number;
  y: number;
}

/** Layered DAG: x is the step ordinal, y is the branch lane. The first child of
 *  a node inherits its lane, later children open a new one, so a fork reads as a
 *  vertical split at the exact step where it happened. Click selects; the
 *  graph never guesses an edge — it draws `parent_id`. */
export function BranchGraph() {
  const byId = useStore((s) => s.byId);
  const order = useStore((s) => s.order);
  const activeId = useStore((s) => s.activeId);
  const selectedId = useStore((s) => s.selectedId);
  const select = useStore((s) => s.select);
  const send = useStore((s) => s.send);

  const { placed, width, height, lanes } = useMemo(() => {
    const pos = new Map<string, Placed>();
    const laneOf = new Map<string, number>();
    let nextLane = 0;
    const childCount = new Map<string, number>();
    for (const id of order) {
      const n = byId[id];
      if (!n) continue;
      if (n.parent_id === null) {
        laneOf.set(id, nextLane++);
      } else {
        const seen = childCount.get(n.parent_id) ?? 0;
        childCount.set(n.parent_id, seen + 1);
        const parentLane = laneOf.get(n.parent_id) ?? 0;
        laneOf.set(id, seen === 0 ? parentLane : nextLane++);
      }
      pos.set(id, { node: n, x: n.step_index * DX + 14, y: (laneOf.get(id) ?? 0) * DY + 14 });
    }
    const placed = order.map((id) => pos.get(id)).filter((p): p is Placed => Boolean(p));
    const maxX = placed.reduce((m, p) => Math.max(m, p.x), 0);
    const maxY = placed.reduce((m, p) => Math.max(m, p.y), 0);
    return { placed, width: maxX + 24, height: maxY + 24, lanes: nextLane };
  }, [byId, order]);

  if (placed.length === 0) {
    return <div className="p-4 text-xs text-stone-500">The branch tree appears here.</div>;
  }

  return (
    <div className="h-full overflow-auto p-2">
      <svg width={width} height={height} role="img" aria-label="branch tree" data-testid="graph">
        {placed.map(({ node, x, y }) => {
          if (!node.parent_id) return null;
          const p = placed.find((q) => q.node.node_id === node.parent_id);
          if (!p) return null;
          const d =
            p.y === y
              ? `M ${p.x} ${p.y} L ${x} ${y}`
              : `M ${p.x} ${p.y} C ${p.x + 10} ${p.y}, ${x - 10} ${y}, ${x} ${y}`;
          const onActive = node.node_id === activeId;
          return (
            <path
              key={`e-${node.node_id}`}
              d={d}
              fill="none"
              stroke={onActive ? "#38bdf8" : "#57534e"}
              strokeWidth={onActive ? 2 : 1.25}
            />
          );
        })}
        {placed.map(({ node, x, y }) => {
          const isActive = node.node_id === activeId;
          const isSelected = node.node_id === selectedId;
          const isForkChild = node.forced_token_id !== null;
          return (
            <g key={node.node_id} data-testid="gnode" onClick={() => select(node.node_id)} onDoubleClick={() => send("resume_to", { node_id: node.node_id })} className="cursor-pointer">
              <title>{`${node.node_id} step ${node.step_index} · token ${node.token_id} · H=${node.entropy.toFixed(2)}`}</title>
              <circle
                cx={x}
                cy={y}
                r={isActive ? 6 : 4.5}
                fill={isForkChild ? "#0ea5e9" : "#a8a29e"}
                stroke={isSelected ? "#ffffff" : isActive ? "#38bdf8" : "none"}
                strokeWidth={isSelected ? 2 : 1.5}
              />
            </g>
          );
        })}
      </svg>
      <div className="px-1 pt-1 text-[11px] text-stone-500">
        {placed.length} nodes · {lanes} lane{lanes === 1 ? "" : "s"} · click to inspect, double-click to resume
      </div>
    </div>
  );
}
