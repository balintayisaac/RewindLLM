// Wire types. Every field here is emitted by engine/tree.py::_node_wire and
// engine/actor.py event .to_wire(); the UI never invents a field.

export interface Candidate {
  token_id: number;
  text: string;
  logit: number;
  prob: number;
  logprob: number;
  rank: number;
}

export interface RngStateWire {
  bit_generator: string;
  state: number;
  inc: number;
  has_uint32: number;
  uinteger: number;
}

export interface CfgWire {
  temperature: number;
  top_k: number;
  top_p: number;
  min_p: number;
  seed: number;
}

export interface NodeWire {
  node_id: string;
  parent_id: string | null;
  step_index: number;
  pos: number;
  token_id: number;
  token_text: string;
  token_bytes: string; // base64
  logit: number;
  prob: number;
  logprob: number;
  candidates: Candidate[];
  entropy: number;
  rng_state: RngStateWire;
  cfg: CfgWire;
  kv_blob_id: string | null;
  created_ms: number;
  forced_token_id: number | null;
}

export interface TreeWire {
  session_id: string;
  prompt_tokens: number[];
  nodes: NodeWire[];
  edges: [string, string][];
  active_node_id: string | null;
}

export interface SessionInfo {
  session_id: string;
  state: string;
  model_desc: string;
  n_ctx: number;
  n_seq_max: number;
  capacity_per_branch: number;
}

export interface Telemetry {
  rss_bytes: number;
  kv_live_bytes: number;
  kv_disk_bytes: number;
  snapshot_count: number;
  kv_bytes_per_token?: number;
  kv_total_bytes?: number;
  kv_budget_bytes?: number;
  last_restore_ms?: number | null;
  last_step_ms?: number | null;
}

export type EventType =
  | "node" | "state" | "tree" | "telemetry" | "export" | "error" | "done" | "resync";

export interface WireEvent {
  type: EventType;
  seq: number;
  [k: string]: unknown;
}

export interface Command {
  op: string;
  node_id?: string;
  token_id?: number;
  cfg?: CfgWire;
}

/** One aligned step of a branch diff (engine/diff.py::StepDelta via server _step_wire). */
export interface DiffStep {
  step_index: number;
  pos_a: number | null;
  pos_b: number | null;
  token_a: number | null;
  token_b: number | null;
  text_a: string | null;
  text_b: string | null;
  prob_a: number | null;
  prob_b: number | null;
  entropy_a: number | null;
  entropy_b: number | null;
  kind: "same" | "text" | "prob" | "logit" | "diverged" | "a_ended" | "b_ended";
}

export interface DiffWire {
  prefix_len: number;
  first_divergence: DiffStep | null;
  logit_deltas: { max: number; mean: number; count: number };
  sampler_changed: boolean;
  rng_diverged_at: number | null;
  meta: Record<string, unknown>;
  steps: DiffStep[];
}

export interface TraceInfo {
  trace_id: string;
  nodes: number;
  tips: string[];
  created_ms: number;
}
