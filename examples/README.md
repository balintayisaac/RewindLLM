# Examples

- `hello.trace.json` — a 3-token greedy trace recorded with `rewindllm run --prompt "A key-value cache is" -n 3 --temperature 0`.
  Assert it in CI with `rewindllm assert examples/hello.trace.json` or the pytest fixture:

  ```python
  def test_generation_did_not_drift(rewindllm):
      result = rewindllm.assert_trace("examples/hello.trace.json")
      assert result.ok, result.mismatch
  ```

Traces are tied to the model fingerprint (model file + context geometry), so record your own traces
against your own GGUF and commit them next to the tests that generate them.
