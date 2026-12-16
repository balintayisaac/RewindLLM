import { dismissNotice, useStore } from "../store";
import type { Severity } from "../store";

const TONE: Record<Severity, string> = {
  error: "border-red-500/60 bg-red-950/50 text-red-100",
  warn: "border-amber-500/60 bg-amber-950/40 text-amber-100",
  info: "border-sky-500/50 bg-sky-950/40 text-sky-100",
};

/** Every failure the user can hit lands here, with a dismiss control. */
export function Notices() {
  const notices = useStore((s) => s.notices);
  if (notices.length === 0) return null;

  return (
    <div className="border-b border-stone-800 bg-stone-900/60">
      <ul aria-label="notifications" className="flex flex-col gap-1 px-4 py-2">
        {notices.map((n) => (
          <li
            key={n.id}
            data-testid="notice"
            data-severity={n.severity}
            role={n.severity === "error" ? "alert" : "status"}
            className={`flex items-start gap-2 rounded border px-2 py-1 text-xs ${TONE[n.severity]}`}
          >
            <span className="mt-px shrink-0 rounded bg-black/30 px-1 font-mono text-[10px] uppercase tracking-wide">
              {n.severity}
            </span>
            <span className="min-w-0 flex-1 break-words">
              <span className="font-semibold">{n.title}</span>
              {n.detail ? <span className="opacity-80"> — {n.detail}</span> : null}
            </span>
            <button
              type="button"
              onClick={() => dismissNotice(n.id)}
              aria-label={`Dismiss: ${n.title}`}
              className="-mr-1 shrink-0 rounded px-1 text-sm leading-4 opacity-70 hover:bg-black/25 hover:opacity-100"
            >
              ×
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
