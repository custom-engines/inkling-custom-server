# Paste this into `custom-engines/.github/profile/README.md`

Copy everything below the line into the `profile/README.md` of the
`custom-engines/.github` repository to render it on the organization page.

---

# CEM — Custom Engines for Models

Hand-tuned inference engines for open models. Each repo specializes one model
for one backend: model-specific kernels, measured numbers, and a documented
layout you already know.

## Engines

| Engine | Model | Backend | Prefill | Decode | Status |
|---|---|---|---:|---:|---|
| [`cem-inkling2-mlx`](https://github.com/custom-engines/cem-inkling2-mlx) | Inkling-2-Mini | MLX + Metal | 412 tok/s | 49.7 tok/s | beta |

## What "custom" means

- Kernels written for the model's real shapes, not generic GEMMs.
- Fused operations where a dispatch would dominate.
- Published benchmarks with the machine, method, and commit attached.
- Weights are never redistributed; each repo states which license applies.

## Using an engine

Every engine repo has the same entry points:

```bash
python -m pip install -e '.[dev]'
./serve.sh auto
```

Then call the OpenAI-compatible endpoint on `127.0.0.1:8080`.

## Adding an engine

Start from `cem-engine-template` and follow the checklist in that repo's
`docs/publishing.md`. One model, one backend, one repository.

## License

Engine code is Apache-2.0 unless the repo says otherwise. Model weights keep
their upstream license.
