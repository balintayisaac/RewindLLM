## What and why

<!-- One or two sentences. Link the issue if there is one: "Closes #12". -->

## How it was checked

- [ ] `make test` is green (numbers from the run, not from memory)
- [ ] Any new gate or assertion can fail: say what change turns it red
- [ ] No public API hands out a live `Model`, `Context`, `KVManager`, `Tracer` or `SessionCore`
- [ ] New numbers (latency, bytes, RSS) were measured on this change and their method is named
- [ ] Docs / CHANGELOG updated if a user can notice the change

## Notes for the reviewer

<!-- Anything you are unsure about, or deliberately left out. -->
