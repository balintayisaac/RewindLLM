import type { ReactNode } from "react";
import { useStore } from "../store";

function Btn(props: {
  onClick: () => void;
  children: ReactNode;
  testid: string;
  tone?: "primary" | "ghost";
  disabled?: boolean;
}) {
  const tone =
    props.tone === "primary"
      ? "bg-emerald-600 text-white hover:bg-emerald-500"
      : "bg-stone-800 text-stone-100 hover:bg-stone-700";
  return (
    <button
      data-testid={props.testid}
      onClick={props.onClick}
      disabled={props.disabled}
      className={`rounded px-3 py-1.5 text-xs font-medium disabled:cursor-not-allowed disabled:opacity-40 ${tone}`}
    >
      {props.children}
    </button>
  );
}

export function Controls() {
  const runState = useStore((s) => s.runState);
  const selectedId = useStore((s) => s.selectedId);
  const conn = useStore((s) => s.conn);
  const send = useStore((s) => s.send);
  const exportTrace = useStore((s) => s.exportTrace);
  const disabled = conn !== "live";

  return (
    <div className="flex flex-wrap items-center gap-2 border-t border-stone-800 p-3">
      <Btn
        testid="play"
        tone="primary"
        onClick={() => send("start")}
        disabled={disabled || runState === "running" || runState === "done"}
      >
        Play
      </Btn>
      <Btn testid="pause" onClick={() => send("pause")} disabled={disabled || runState !== "running"}>
        Pause
      </Btn>
      <Btn
        testid="step"
        onClick={() => send("step")}
        disabled={disabled || (runState !== "running" && runState !== "paused")}
      >
        Step +1
      </Btn>
      <Btn
        testid="resume"
        onClick={() => selectedId && send("resume_to", { node_id: selectedId })}
        disabled={disabled || !selectedId}
      >
        Resume selected
      </Btn>
      <span className="mx-2 h-4 w-px bg-stone-800" />
      <Btn testid="export-json" onClick={() => void exportTrace("json")} disabled={disabled}>
        Export JSON
      </Btn>
      <Btn testid="export-sqlite" onClick={() => void exportTrace("sqlite")} disabled={disabled}>
        Export SQLite
      </Btn>
      <span data-testid="run-state" className="ml-auto text-[11px] text-stone-500">
        {runState} · stream {conn}
      </span>
    </div>
  );
}
