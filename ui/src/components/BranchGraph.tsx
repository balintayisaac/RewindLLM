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
    // Lanes are a property of the branch, not of insertion order: a child arrives
    // *after* its siblings may already have descendants, so walking `order` and
    // handing out lanes on arrival put a fork's continuation back on the parent's
    // lane (it looked like the branches merged). Build the children map first, sort
    // each list by step, then walk depth-first so a child's whole subtree keeps the
    // lane it opened.
    const children = new Map<string, NodeWire[]>();
    for (const id of order) {
      const n = byId[id];
      if (!n || n.parent_id === null) continue;
      const list = children.get(n.parent_id) ?? [];
      list.push(n);
      children.set(n.parent_id, list);
    }
    for (const list of children.values()) {
      list.sort((a, b) => a.step_index - b.step_index || a.node_id.localeCompare(b.node_id));
    }

    const laneOf = new Map<string, number>();
    let nextLane = 0;
    const visit = (id: string, lane: number) => {
      laneOf.set(id, lane);
      const kids = children.get(id) ?? [];
      kids.forEach((kid, i) => visit(kid.node_id, i === 0 ? lane : nextLane++));
    };
    for (const id of order) {
      const n = byId[id];
      if (n && n.parent_id === null) visit(id, nextLane++);
    }
    for (const id of order) if (!laneOf.has(id)) laneOf.set(id, 0);   // defensive: never drop a node

    const pos = new Map<string, Placed>();
    for (const id of order) {
      const n = byId[id];
      if (!n) continue;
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
            <g key={node.node_id} data-testid="gnode" data-lane={Math.round(y / 28)} onClick={() => select(node.node_id)} onDoubleClick={() => send("resume_to", { node_id: node.node_id })} className="cursor-pointer">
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
