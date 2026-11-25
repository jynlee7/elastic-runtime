# elastic-runtime

A Rust runtime for local AI models on Apple Silicon that treats memory as elastic. It streams weights and KV cache between RAM and SSD, and shrinks before a game launches instead of after the system starts swapping.

Early work in progress. See [PLAN.md](PLAN.md) for stages and what "done" means for each.
