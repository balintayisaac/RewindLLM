import { BranchGraph } from "./components/BranchGraph";
import { Controls } from "./components/Controls";
import { Inspector } from "./components/Inspector";
import KvPanel from "./components/KvPanel";
import { NewSession } from "./components/NewSession";
import { Notices } from "./components/Notices";
import { TokenStream } from "./components/TokenStream";
import { TopBar } from "./components/TopBar";
import { useStore } from "./store";

export default function App() {
  const session = useStore((s) => s.session);
  const trace = useStore((s) => s.trace);
  const open = session !== null || trace !== null;
  return (
    <div className="flex h-full flex-col bg-stone-950 text-stone-100">
      <TopBar />
      {session && <KvPanel />}
      <Notices />
      {!open ? (
        <NewSession />
      ) : (
        <main className="grid min-h-0 flex-1 grid-cols-[minmax(0,1fr)_380px]">
          <section className="flex min-h-0 flex-col">
            <div className="min-h-0 flex-1 overflow-auto border-b border-stone-800">
              <TokenStream />
            </div>
            <div className="h-52 shrink-0 border-b border-stone-800">
              <BranchGraph />
            </div>
            {session && <Controls />}
          </section>
          <aside aria-label="token inspector" className="min-h-0 overflow-hidden border-l border-stone-800 bg-stone-900/40">
            <Inspector />
          </aside>
        </main>
      )}
    </div>
  );
}
