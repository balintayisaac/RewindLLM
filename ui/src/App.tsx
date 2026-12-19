import { useEffect } from "react";
import { BranchGraph } from "./components/BranchGraph";
import { Controls } from "./components/Controls";
import { Inspector } from "./components/Inspector";
import KvPanel from "./components/KvPanel";
import { NewSession } from "./components/NewSession";
import { Notices } from "./components/Notices";
import { TokenStream } from "./components/TokenStream";
import { TopBar } from "./components/TopBar";
import { useStore } from "./store";
import type { NodeWire } from "./types";

export default function App() {
  const session = useStore((s) => s.session);
  const trace = useStore((s) => s.trace);
  const open = session !== null || trace !== null;

  // A reload should not orphan the session the server still holds: adopt it.
  useEffect(() => {
    let cancelled = false;
    void (async () => {
      const found = await useStore.getState().reattach();
      if (found && cancelled) useStore.getState().detach();
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Keyboard: Space toggles play/pause, ArrowLeft/Right walks the active branch for
  // the inspector. Inputs keep their keys; a trace replay has no live socket so only
  // the arrows work there.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable)) return;
      const s = useStore.getState();
      if (!s.session && !s.trace) return;
      if (e.key === " ") {
        if (!s.session || s.conn !== "live") return;
        e.preventDefault();
        if (s.runState === "running") s.send("pause");
        else if (s.runState === "paused") s.send("start");
      } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        const path: NodeWire[] = [];
        let cur = s.activeId ? s.byId[s.activeId] : undefined;
        const seen = new Set<string>();
        while (cur && !seen.has(cur.node_id)) {
          seen.add(cur.node_id);
          path.push(cur);
          cur = cur.parent_id ? s.byId[cur.parent_id] : undefined;
        }
        path.reverse();
        if (path.length === 0) return;
        e.preventDefault();
        let idx = path.findIndex((n) => n.node_id === (s.selectedId ?? s.activeId));
        if (idx < 0) idx = path.length - 1;
        const next = Math.max(0, Math.min(path.length - 1, idx + (e.key === "ArrowRight" ? 1 : -1)));
        s.select(path[next].node_id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return (
    <div className="flex h-full flex-col bg-stone-950 text-stone-100">
      <TopBar />
      {session && <KvPanel />}
      <Notices />
      {!open ? (
        <NewSession />
      ) : (
        <main className="grid min-h-0 flex-1 grid-cols-1 overflow-y-auto lg:grid-cols-[minmax(0,1fr)_380px] lg:overflow-hidden">
          <section className="flex min-h-0 flex-col">
            <div className="min-h-0 flex-1 overflow-auto border-b border-stone-800">
              <TokenStream />
            </div>
            <div className="h-52 shrink-0 border-b border-stone-800">
              <BranchGraph />
            </div>
            {session && <Controls />}
          </section>
          <aside aria-label="token inspector" className="min-h-0 overflow-hidden border-t border-stone-800 bg-stone-900/40 lg:border-t-0 lg:border-l">
            <Inspector />
          </aside>
        </main>
      )}
    </div>
  );
}
