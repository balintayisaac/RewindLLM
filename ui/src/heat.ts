// Entropy -> colour. The scale is pinned in the legend: 0 bits is certain
// (green), 4 bits and up is maximally ambiguous for this model (red). The
// number is always shown next to the colour; the colour is a reading aid, not
// the datum. Node entropy comes from a full-vocabulary softmax at T=1.
const STOPS: [number, [number, number, number]][] = [
  [0, [52, 211, 153]],
  [0.5, [251, 191, 36]],
  [1, [248, 113, 113]],
];

export const ENTROPY_SCALE_BITS = 4;

function mix(a: [number, number, number], b: [number, number, number], t: number): string {
  const c = a.map((v, i) => Math.round(v + (b[i] - v) * t));
  return `rgb(${c[0]} ${c[1]} ${c[2]})`;
}

/** Background colour for a token pill, and a foreground that stays readable on it. */
export function heat(entropy: number): { bg: string; fg: string } {
  const t = Math.min(1, Math.max(0, entropy / ENTROPY_SCALE_BITS));
  for (let i = 1; i < STOPS.length; i++) {
    const [t1, c1] = STOPS[i];
    const [t0, c0] = STOPS[i - 1];
    if (t <= t1) return { bg: mix(c0, c1, (t - t0) / (t1 - t0)), fg: t > 0.35 ? "#1c1917" : "#052e1b" };
  }
  return { bg: mix(STOPS[1][1], STOPS[2][1], 1), fg: "#1c1917" };
}

export function fmtBytes(n: number | null | undefined): string {
  if (n === null || n === undefined) return "—";
  const units = ["B", "KiB", "MiB", "GiB"];
  let v = n;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(v < 10 && i > 0 ? 1 : 0)} ${units[i]}`;
}

/** Token text for display: newlines and tabs become visible glyphs, spaces are kept. */
export function visible(text: string): string {
  return text.replace(/\n/g, "⏎").replace(/\t/g, "⇥");
}
