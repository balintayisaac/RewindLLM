import { useState } from "react";
import { useStore } from "../store";

const PROMPT = "A key-value cache is";

export function NewSession() {
  const create = useStore((s) => s.create);
  const busy = useStore((s) => s.busy);
  const error = useStore((s) => s.error);
  const [prompt, setPrompt] = useState(PROMPT);
  const [maxTokens, setMaxTokens] = useState(48);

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
          rows={3}
          className="rounded border border-stone-700 bg-stone-900 p-2 font-mono text-sm normal-case tracking-normal text-stone-100 outline-none focus:border-emerald-500"
        />
      </label>
      <div className="flex items-end gap-3">
        <label className="flex flex-col gap-1 text-xs uppercase tracking-wide text-stone-400">
          max tokens
          <input
            data-testid="max-tokens"
            type="number"
            min={1}
            max={200}
            value={maxTokens}
            onChange={(e) => setMaxTokens(Number(e.target.value))}
            className="w-24 rounded border border-stone-700 bg-stone-900 p-2 font-mono text-sm text-stone-100 outline-none focus:border-emerald-500"
          />
        </label>
        <button
          data-testid="create"
          disabled={busy || prompt.trim().length === 0}
          onClick={() => void create(prompt, maxTokens)}
          className="rounded bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
        >
          {busy ? "loading model…" : "Create session"}
        </button>
      </div>
      {error && <p className="text-xs text-red-400">{error}</p>}
      <p className="text-[11px] leading-relaxed text-stone-500">
        Colour is Shannon entropy of the model&apos;s native T=1 distribution over the full vocabulary: green is
        certain, red is 4+ bits of ambiguity. The number is always in the tooltip and the inspector — the colour is a
        reading aid.
      </p>
    </div>
  );
}
