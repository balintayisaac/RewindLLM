import { useState } from "react";
import { useStore } from "../store";

const PROMPT = "A key-value cache is";
const MAX_TOKENS_LIMIT = 200;

export function NewSession() {
  const create = useStore((s) => s.create);
  const creating = useStore((s) => s.creating);
  const openTrace = useStore((s) => s.openTrace);
  const [prompt, setPrompt] = useState(PROMPT);
  const [maxTokens, setMaxTokens] = useState("48");

  const tokens = Number.parseInt(maxTokens, 10);
  const tokensOk = Number.isInteger(tokens) && tokens >= 1 && tokens <= MAX_TOKENS_LIMIT;
  const canCreate = !creating && prompt.trim().length > 0 && tokensOk;

  const submit = () => {
    if (canCreate) void create(prompt, tokens);
  };

  return (
    <div className="mx-auto flex w-full max-w-2xl flex-col gap-4 p-8">
      <div>
        <h1 className="text-2xl font-semibold text-stone-100">Rewind a generation.</h1>
        <p className="mt-1 text-sm text-stone-400">
          Pause mid-stream, inspect the full logit distribution at any token, and fork a branch from a different
          candidate — the KV cache is restored, not recomputed.
        </p>
      </div>
      <label className="flex flex-col gap-1 text-xs uppercase tracking-wide text-stone-400">
        prompt
        <textarea
          data-testid="prompt"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
              e.preventDefault();
              submit();
            }
          }}
          rows={3}
          disabled={creating}
          className="rounded border border-stone-700 bg-stone-900 p-2 font-mono text-sm normal-case tracking-normal text-stone-100 focus:border-emerald-500 disabled:opacity-60"
        />
      </label>
      <div className="flex items-end gap-3">
        <label className="flex flex-col gap-1 text-xs uppercase tracking-wide text-stone-400">
          max tokens
          <input
            data-testid="max-tokens"
            type="number"
            inputMode="numeric"
            min={1}
            max={MAX_TOKENS_LIMIT}
            step={1}
            value={maxTokens}
            onChange={(e) => setMaxTokens(e.target.value)}
            disabled={creating}
            className="w-24 rounded border border-stone-700 bg-stone-900 p-2 font-mono text-sm text-stone-100 focus:border-emerald-500 disabled:opacity-60"
          />
        </label>
        <button
          type="button"
          data-testid="create"
          disabled={!canCreate}
          aria-busy={creating}
          onClick={submit}
          className="rounded bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {creating ? "Creating session…" : "Create session"}
        </button>
      </div>
      {!tokensOk && (
        <p className="text-xs text-amber-300" role="status">
          max tokens must be a whole number from 1 to {MAX_TOKENS_LIMIT}.
        </p>
      )}
      <div className="flex flex-wrap items-center gap-3 rounded border border-stone-800 bg-stone-900/40 px-3 py-2 text-xs text-stone-400">
        <span className="font-semibold text-stone-300">Have a trace?</span>
        <label className="cursor-pointer rounded bg-stone-800 px-2 py-1 text-stone-200 hover:bg-stone-700 has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-emerald-400">
          Open a trace…
          <input
            data-testid="trace-open"
            type="file"
            accept=".json,.rewind,application/json"
            className="sr-only"
            disabled={creating}
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (file) void openTrace(file);
            }}
          />
        </label>
        <span className="text-[11px] text-stone-500">
          A JSON trace exported here (or sent to you) replays read-only — no model, no server session.
        </span>
      </div>
      <p className="text-[11px] leading-relaxed text-stone-500">
        Colour is Shannon entropy of the model&apos;s native T=1 distribution over the full vocabulary: green is
        certain, red is 4+ bits of ambiguity. The number is always in the inspector and in each token&apos;s tooltip;
        the colour is a reading aid. Creating a session tokenizes and prefills the prompt, so it takes a moment.
        ⌘/Ctrl+Enter starts it.
      </p>
    </div>
  );
}
