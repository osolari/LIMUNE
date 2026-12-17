# Instructions for AI agents working in this repository

## Project

LIMUNE (Likelihood-Integrated MUlti-scale Neighbour Embedding): a dimensionality-reduction method with one explicit objective, KL(P || Q) over a log-uniform mixture of neighbourhood scales plus a maximum-likelihood MDS model for point-to-landmark distances, built to replace MERIDIAN (openevidence/meridian) with a principled formulation. The package is in `src/limune/`, the benchmark harness in `bench/`, job tooling in `scripts/` and `jobs/`, plans in `docs/dev/`.

## Focus

Code (`src/limune/`, `tests/`, `bench/`, `scripts/`) and, from Phase 5, the manuscript (`docs/manuscripts/`).
Plans live in `docs/dev/` (`PLANS_00.md` design and Gate 0; `PLANS_01.md` Phases 1 and 2). Do not create review files.

## Rules

- Never add the AI agent as a co-author, in commit trailers or anywhere else.
- **Language.** Use British English. Do not use em-dashes.
- **Claims.** State only what was computed or proved. Mark planned results as placeholders, and flag uncertainty. Report MERIDIAN's and AnchorMap's numbers as self-reported unless we reran them.
- **Vendored code.** `bench/anchormap/` (BSD-3) and `bench/meridian/` (MIT) are third-party. Keep their licence files; record every change in `THIRD_PARTY_NOTICES.md`; mark changed lines with a `LIMUNE:` comment.
- **Published numbers.** Never overwrite `bench/anchormap/results/` (AnchorMap's published scores). Our outputs go to `runs/` (not committed) and, once archived for the paper, `results/`.
- **Benchmark discipline.** The 71-dataset suite is the development set. Defaults are frozen before the held-out suite is run, and the held-out list is committed before any held-out run.
- **Figures.**
  - Full box, black axes.
  - Colours: steelblue, forestgreen, black, crimson, goldenrod. LIMUNE steelblue, MERIDIAN crimson, AnchorMap goldenrod, t-SNE forestgreen, UMAP black; other methods grey.
  - Size for the single-column text width of 6.3 in.
- **Tests.** Before any commit that touches `src/`, `pytest` must pass.

## Commands

```bash
pip install -e ".[dev,bench]" && pytest
python scripts/fetch_data.py --set pilot          # build data/ cache, report manual downloads
python scripts/make_jobs.py                       # jobs/phase1_baselines.txt, jobs/phase2_pilot.txt
python scripts/run_queue.py --jobs jobs/phase2_pilot.txt --slots 0 1 2 3 4 5 6 7    # 8xA10 node
python bench/stats.py                             # mean ranks, bootstrap CIs, Friedman/Nemenyi, Bayesian signed-rank
```
