# Security policy

## Reporting a vulnerability

Open a private report through GitHub: **Security → Report a vulnerability** on this repository.
Do not open a public issue for anything that could let a remote page or socket run code, read files
outside a session's spill directory, or crash the server.

You can expect an acknowledgement within a few days. This is a small project maintained by
volunteers; there is no paid bug bounty.

## What is in scope

- The FastAPI server (`server/app.py`): request validation, the websocket protocol, the trace
  import path, file paths derived from client input.
- The native boundary (`engine/llama_bindings.py`, `engine/kv_manager.py`): ctypes struct layout,
  buffer sizes, state blob validation.
- The UI (`ui/`): anything that would let a crafted trace payload execute script in another user's
  browser when they open it.

## What is by design

- The server binds to `127.0.0.1` by default and has no authentication. It is a local developer
  tool; do not expose it to an untrusted network. Run it behind a reverse proxy with auth if you
  must.
- `POST /sessions` accepts a local `model_path` from the caller. Anyone who can reach the API can
  ask the server to load a file as a GGUF. That is the same trust boundary as a local user.
- Uploaded traces are parsed as data and rendered as text; they are never executed, and exports
  are written only under the configured spill directory.
