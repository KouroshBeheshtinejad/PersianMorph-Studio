# Repository Guidance

Read `copilot-instructions.md` before changing the project.

This is a local-first Persian UPOS tagging research project. Preserve official UD Persian-PerDT splits, exact input-word alignment, dataset attribution, and honest model status.

- Do not commit generated model weights or download/train Transformer weights automatically.
- Keep API binding on `127.0.0.1`.
- Keep the exported HTML fully offline-capable with real embedded corpus and experiment data.
- Never fabricate metrics or present unavailable model results as zero.
- Use official train/dev/test partitions only.
- Preserve multiword-token rows and empty-node rows correctly.
