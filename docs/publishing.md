# Publishing standard for CEM engines

CEM — **Custom Engines for Models** — publishes one repository per
model + backend pair. Every engine repo uses the same layout, so users can move
between engines without relearning the project.

This document is also the checklist for turning a private working tree into a
public repo.

## Name

| Item | Recommendation |
|---|---|
| GitHub org handle | `custom-engines` |
| Display name | `CEM — Custom Engines for Models` |
| Tagline | Hand-tuned inference engines for open models |
| Repo pattern | `cem-<model>-<backend>` |
| This repo | `cem-inkling2-mlx` |

`Custom Engines for Models` is grammatical and clear. Keep the acronym CEM.
Fallback handles if `custom-engines` is taken: `cem-engines`,
`custom-engines-for-models`. Do not use a handle that claims affiliation with a
model vendor.

Grammar notes for the original request:

- "I need to create an organization like CEM" → "I need to create an
  organization called CEM."
- "then we will regularly publish engines like this" → "Then we will regularly
  publish engines like this one."

## Required files

Every engine repo must contain:

| File | Purpose |
|---|---|
| `README.md` | What it is, measured results, quickstart, weights policy |
| `LICENSE` | Apache-2.0 unless the code must match an upstream copyleft license |
| `NOTICE` | Upstream code and model attribution, weights disclaimer |
| `pyproject.toml` | Installable package, pinned runtime dependencies |
| `CONTRIBUTING.md` | How to run tests, what a good PR contains |
| `SECURITY.md` | How to report a vulnerability privately |
| `.gitignore` | Must exclude weights, caches, native build output |
| `docs/architecture.md` | Shapes and semantics the kernels assume |
| `docs/kernels.md` | Kernel inventory, thresholds, measured speedups |
| `docs/benchmarks.md` | Machine, method, tables, caveats |
| `scripts/build_*.sh` | Any native build step, runnable by a new user |
| `tests/` | Correctness tests against reference math |

Optional but recommended: `CHANGELOG.md`, `Makefile`, `.github/workflows/`.

## README skeleton

Keep this order. Readers want results first, then a reason to trust them.

```markdown
# CEM — <Model> on <Backend>

One paragraph: what the model is and what "custom" means here.

> Status: maturity, supported hardware, known limits.

## Results
Table: upstream baseline vs this engine, with machine and method in one line.

## Why it is fast
Three to five bullets, each naming a file and a measured speedup.

## Quickstart
Install, fetch weights, convert, serve, curl.

## Modes / configuration

## Repository layout

## Model weights
State that weights are not redistributed and whose license applies.

## Contributing / License
```

## Weights policy

- Never commit `.gguf`, `.safetensors`, or converted model directories.
- Never attach weights to a GitHub release.
- State that the code license does not cover the weights.
- Link to the upstream weight source instead of mirroring it.
- Record the exact weight file names and quantization in the README.
- If a model license forbids redistribution or commercial use, say so in
  `NOTICE`.

## Engine matrix

Keep one table in the org profile README. Update it when an engine ships.

| Engine | Model | Backend | Prefill | Decode | Status |
|---|---|---|---:|---:|---|
| `cem-inkling2-mlx` | Inkling-2-Mini | MLX + Metal | 412 tok/s | 49.7 tok/s | beta |

## Release process

1. Run `pytest -q tests` on a clean checkout.
2. Run `scripts/bench_metrics.py` and update `docs/benchmarks.md`. Replace stale
   numbers; do not append new ones.
3. Update `CHANGELOG.md` and the version in `pyproject.toml`.
4. Tag `vX.Y.Z` and push the tag.
5. Create a GitHub release with notes only. No weights, no dylibs.
6. Update the engine matrix in the org profile.
7. Announce with the measured table and the exact commit tested.

## Review checklist before making a repo public

- [ ] No absolute home paths in code, scripts, or docs.
- [ ] No secrets, tokens, or private hostnames.
- [ ] `grep -rn "/Users/"` returns nothing outside examples.
- [ ] `git status` shows no weights or build artifacts.
- [ ] Every benchmark in the README also appears in `docs/benchmarks.md`.
- [ ] Every claim has a machine and a method attached.
- [ ] Native build step works from a fresh clone.
- [ ] License and attribution reviewed for both code and weights.
- [ ] Issue and PR templates present.

## Template repository

Create `cem-engine-template` from this repo with the model-specific parts
removed:

1. Keep `docs/`, `scripts/`, `tests/`, and the file layout.
2. Replace `inkling_mlx/` with `<engine>/` and a minimal `server.py`.
3. Leave `docs/architecture.md` and `docs/kernels.md` as TODO skeletons.
4. Keep the README skeleton and the review checklist above.

New engines then start from the template instead of from an existing engine,
which avoids inheriting another model's constants.
