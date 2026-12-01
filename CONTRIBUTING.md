# Contributing

Thanks for helping improve a CEM engine. This repo is one engine in a family, so
changes should keep the shared layout intact.

## Before you start

- Open an issue for anything larger than a bug fix or a kernel tuning change.
- Do not commit weights, converted model directories, or compiled `.dylib`
  files.
- Keep model-specific constants inside the model module, not in shared helpers.

## Development setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

Kernel tests need a Metal device:

```bash
python -m pytest -q tests
```

Formatting and lint:

```bash
ruff check . --fix     # import order and unused names; rules are pinned in pyproject.toml
ruff format .          # optional: apply consistent wrapping
```

## What a good change looks like

1. **Correctness first.** Every kernel change needs a test that compares
   against naive MLX math, including edge shapes (`t_len = 1`, partial tiles,
   sliding-window boundaries).
2. **Measured speed.** State the before/after number, the machine, and the
   command you ran. Unmeasured "should be faster" changes are not accepted for
   the hot path.
3. **Bounded scope.** One kernel or one behavior per PR.
4. **Docs updated.** If you add a kernel, update `docs/kernels.md`. If numbers
   change, update `docs/benchmarks.md`.

## Reporting results

Use this format:

```
Machine: Apple M4 Pro, 48 GB, macOS 15.x, MLX 0.32.0
Command: python scripts/bench_metrics.py 8080
Before:  decode 49.7 tok/s, prefill 3013t 412 tok/s
After:   decode 51.2 tok/s, prefill 3013t 421 tok/s
Notes:   changed the MoE tile from BM=32 to BM=64
```

## Pull requests

- Describe the problem, the change, and the verification.
- Link the issue when one exists.
- Keep the PR description free of pasted benchmark logs longer than 50 lines;
  put long logs in a gist.

## License

By contributing, you agree that your contribution is licensed under the
Apache License 2.0, the same license as this repository.
