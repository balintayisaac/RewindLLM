import type { ReactNode } from "react";
import { useStore } from "../store";

function Btn(props: {
  onClick: () => void;
  children: ReactNode;
  testid: string;
  tone?: "primary" | "ghost";
  disabled?: boolean;
  title?: string;
}) {
  const tone =
    props.tone === "primary"
      ? "bg-emerald-600 text-white hover:bg-emerald-500"
      : "bg-stone-800 text-stone-100 hover:bg-stone-700";
  return (
    <button
      type="button"
      data-testid={props.testid}
      onClick={props.onClick}
      disabled={props.disabled}
      title={props.title}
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
  const session = useStore((s) => s.session);
  const exporting = useStore((s) => s.exporting);
  const send = useStore((s) => s.send);
  const attach = useStore((s) => s.attach);
  const exportTrace = useStore((s) => s.exportTrace);

  const offline = conn !== "live";
  const offlineHint = `the event stream is ${conn} — commands would be dropped`;

  return (
    <div className="flex flex-wrap items-center gap-2 border-t border-stone-800 p-3">
      <Btn
        testid="play"
        tone="primary"
        onClick={() => send("start")}
        disabled={offline || runState === "running" || runState === "done"}
        title={offline ? offlineHint : runState === "done" ? "generation finished — fork or rewind to continue" : "generate"}
      >
        Play
      </Btn>
      <Btn
        testid="pause"
        onClick={() => send("pause")}
        disabled={offline || runState !== "running"}
        title={offline ? offlineHint : "stop stepping until Play or Step"}
      >
        Pause
      </Btn>
      <Btn
        testid="step"
        onClick={() => send("step")}
        disabled={offline || (runState !== "running" && runState !== "paused")}
        title={offline ? offlineHint : "generate exactly one token"}
      >
        Step +1
      </Btn>
      <Btn
        testid="resume"
        onClick={() => selectedId && send("resume_to", { node_id: selectedId })}
        disabled={offline || !selectedId}
        title={offline ? offlineHint : selectedId ? "generate from the selected node" : "select a token first"}
      >
        Resume selected
      </Btn>
      <span className="mx-2 h-4 w-px bg-stone-800" />
      <Btn
        testid="export-json"
        onClick={() => void exportTrace("json")}
        disabled={offline || exporting !== null}
        title={offline ? offlineHint : "write the trace as JSON on the server"}
      >
        {exporting === "json" ? "Exporting…" : "Export JSON"}
      </Btn>
      <Btn
        testid="export-sqlite"
        onClick={() => void exportTrace("sqlite")}
        disabled={offline || exporting !== null}
        title={offline ? offlineHint : "write the trace as SQLite on the server"}
      >
        {exporting === "sqlite" ? "Exporting…" : "Export SQLite"}
      </Btn>
      {offline && session && (
        <Btn
          testid="reconnect"
          onClick={() => attach(session.session_id)}
          disabled={conn === "connecting"}
          title="open a new stream to this session"
        >
          Reconnect
        </Btn>
      )}
      <span
        data-testid="run-state"
        role="status"
        aria-live="polite"
        className="ml-auto text-[11px] text-stone-500"
      >
        {runState} · stream {conn}
      </span>
    </div>
  );
}
