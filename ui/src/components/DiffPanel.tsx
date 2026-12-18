import { fmtNum, fmtProb, visible } from "../heat";
import type { DiffStep, DiffWire } from "../types";

const KIND_TONE: Record<DiffStep["kind"], string> = {
  same: "text-stone-400",
  text: "text-amber-300",
  prob: "text-sky-300",
  logit: "text-sky-300",
  diverged: "text-rose-300",
  a_ended: "text-stone-500",
  b_ended: "text-stone-500",
};

const KIND_LABEL: Record<DiffStep["kind"], string> = {
  same: "same",
  text: "text",
  prob: "prob",
  logit: "logit",
  diverged: "diverged",
  a_ended: "A ended",
  b_ended: "B ended",
};

function Cell({ text, prob, token, missing }: { text: string | null; prob: number | null; token: number | null; missing: string }) {
  if (token === null) {
    return <span className="truncate text-stone-600 italic">{missing}</span>;
  }
  return (
    <span className="flex min-w-0 items-baseline gap-2">
      <span className="truncate font-mono text-[13px] text-stone-100" title={`#${token} ${text ?? ""}`}>
        {visible(text ?? "") || `#${token}`}
      </span>
      <span className="ml-auto shrink-0 font-mono text-[11px] text-stone-400 tabular-nums" title="native probability, T=1">
        {prob === null ? "—" : fmtProb(prob)}
      </span>
    </span>
  );
}

/**
 * Side-by-side view of two root-to-tip paths aligned by step. The row where the
 * two first differ is marked `diff-first`; every other row is `diff-step`.
 * Numbers are the server's — this component formats, it does not compute.
 */
export function DiffPanel({ diff, onClose }: { diff: DiffWire; onClose?: () => void }) {
  const first = diff.first_divergence;
  return (
    <section data-testid="diff-panel" aria-label="branch diff" className="rounded border border-stone-700 bg-stone-950/60">
      <header className="flex flex-wrap items-baseline gap-x-3 gap-y-1 border-b border-stone-800 px-3 py-2 text-[11px] text-stone-400">
        <span className="font-semibold text-stone-200">diff</span>
        <span className="font-mono">prefix {diff.prefix_len} steps</span>
        <span className="font-mono" title="largest absolute difference between the two logit rows over the common steps">
          logit |delta| max {fmtNum(diff.logit_deltas.max, 3)}
        </span>
        <span className="font-mono">sampler changed: {diff.sampler_changed ? "yes" : "no"}</span>
        <span className="font-mono">rng diverged at: {diff.rng_diverged_at === null ? "same" : `step ${diff.rng_diverged_at}`}</span>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            className="ml-auto rounded px-1.5 py-0.5 text-stone-400 hover:bg-stone-800 hover:text-stone-100"
            aria-label="Close diff"
          >
            ✕
          </button>
        )}
      </header>
      {first && (
        <p className="border-b border-stone-800 px-3 py-1.5 text-[11px] text-rose-300">
          first divergence at step {first.step_index}:{" "}
          <span className="font-mono text-stone-200">{visible(first.text_a ?? "—") || `#${first.token_a}`}</span>
          {" vs "}
          <span className="font-mono text-stone-200">{visible(first.text_b ?? "—") || `#${first.token_b}`}</span>
        </p>
      )}
      <ol className="divide-y divide-stone-800/60">
        {diff.steps.map((s) => {
          const isFirst = first !== null && s.step_index === first.step_index;
          return (
            <li
              key={s.step_index}
              data-testid={isFirst ? "diff-first" : "diff-step"}
              data-step={s.step_index}
              data-kind={s.kind}
              className={`grid grid-cols-[3.2rem_minmax(0,1fr)_minmax(0,1fr)_5rem] items-baseline gap-2 px-3 py-1 ${
                isFirst ? "bg-rose-950/30" : ""
              }`}
            >
              <span className="font-mono text-[11px] text-stone-500 tabular-nums">{s.step_index}</span>
              <Cell text={s.text_a} prob={s.prob_a} token={s.token_a} missing="ended" />
              <Cell text={s.text_b} prob={s.prob_b} token={s.token_b} missing="ended" />
              <span className={`text-right font-mono text-[10px] uppercase tracking-wide ${KIND_TONE[s.kind]}`}>
                {KIND_LABEL[s.kind]}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
