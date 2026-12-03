# Adressa 1-week — recorded run artifacts

Per-arm `config.yaml` (the composed Hydra config the run actually used) and
`manifest.json` (commit, data hashes, the full command), plus `metrics.json`
(best-validation metrics) and the paired bootstrap intervals.

These are records of runs that happened. Nothing here is regenerated or
reconstructed; the one gap is stated below.

## Arms

| directory | arm | commit | date | AUC |
|---|---|---|---|---|
| `count-none/` | GLORY `neighbor_method=count`, `edge_weight=none` | `9a93a50` | 2026-12-02 | 0.860633 |
| `count-shrunk_ppmi/` | GLORY `count`, `edge_weight=shrunk_ppmi` | `9a93a50` | 2026-12-02 | 0.882087 |
| `NRMS-count-none/` | NRMS baseline, no graph | `9a93a50` | 2026-12-02 | 0.866868 |
| `shrunk_ppmi-none/` | GLORY `neighbor_method=shrunk_ppmi`, `edge_weight=none` | `52053ff` | 2026-12-02 | 0.863424 |

λ=5, seed 3407, 2 epochs, 49,702 steps, 50,000 validation impressions.
All four carry the **same nine `files_sha256`**, so every pairing in `ci/` is
valid; `compare_runs.py` raises on any impression/user/candidate mismatch
rather than returning a meaningless interval.

## Missing: the two PPMI-selector arms

`count:ppmi` and `ppmi:none` ran on 2026-12-01. The pod had no persistent
volume, Stop destroyed `/workspace`, and nothing was downloaded, so **their
`config.yaml` and `manifest.json` do not exist anywhere** — not in the Dec 1
notebook's saved output either (checked: no `git_commit`, no `files_sha256`).
Only their point estimates survive, as `RECORDED` in the notebooks.

Their commands are deterministic from the runner, so the runs are repeatable:

```
MODEL=GLORY ARMS='count:ppmi'  SKIP_INSTALL=1 bash scripts/run_runpod.sh
MODEL=GLORY ARMS='ppmi:none'   SKIP_INSTALL=1 bash scripts/run_runpod.sh
```

No stand-in config has been committed for them, because a reconstructed file
next to four recorded ones would read as provenance it does not have.

## `trial_manifest.json` is not an Adressa artifact

It belongs to the MIND-small Colab runs
(`notebooks/RunPod_MINDsmall_NRMS.ipynb` consumes it from Drive). The Adressa
runner writes `manifest.json`, and `resume-manifest.json` when resuming
(`scripts/run_experiment.py:186`). `manifest.json` here carries the same
information: `git_commit`, `files_sha256`, `command`, `training`.

## `ci/` — paired user-level bootstrap, 2,000 repeats

20,789 users / 50,000 impressions. All intervals exclude zero.

| file | ΔAUC | 95% CI |
|---|---|---|
| `adressa-paired-wshrunk_ppmi-vs-NRMS-*` | +0.01522 | [+0.01361, +0.01691] |
| `adressa-paired-count-wshrunk_ppmi-*` | +0.02145 | [+0.02008, +0.02289] |
| `adressa-paired-NRMS-vs-count-*` | +0.00623 | [+0.00501, +0.00749] |
| `adressa-paired-shrunk_ppmi-wnone-*` | +0.00279 | [+0.00163, +0.00395] |

The last two were computed locally on CPU after the pod was stopped; the first
two came off the pod.

**Read these as within-session comparisons only.** `count:none` re-ran 1.89%
AUC lower than its 2026-12-01 measurement at the same seed on identical data,
so absolute levels are not stable across training runs and no claim should rest
on a cross-session point-estimate difference. See `provenance/`.

## `provenance/`

| file | what |
|---|---|
| `commits.txt` | both commits, with message and stat |
| `52053ff-to-9a93a50.patch` | the full diff between the two commits used |
| `52053ff-to-9a93a50.stat.txt` | the same, as a summary |
| `git-dirty-explained.txt` | why all four manifests say `git_dirty: true` |
| `preprocessing-code.txt` | blob + sha256 of each pipeline script at `9a93a50` |

GLORY's training path is unchanged between the two commits: the diff adds NRMS
and the notebooks only, and `model=GLORY` is a no-op override because
`configs/adressa.yaml` already sets `override model: GLORY`.

## Adressa preprocessing

Already in the repository — not duplicated here. Pinned by content hash in
`provenance/preprocessing-code.txt`.

- `scripts/data_download.sh` — fetches the 1.4 GB archive
- `scripts/prepare_data.py` — `read_adressa` / `write_adressa`, subcommand
  `adressa-1week`: 7 day-files → CET days 1–4 history, day 5 train, day 6 val,
  day 7 test; 20 uniform negatives at seed 3407
- `scripts/reduce_validation.py` — the 50k validation subsample (`val50k`)

```
python scripts/prepare_data.py adressa-1week --archive <archive> \
    --output data/AdressaSmall --seed 3407 --negatives 20 \
    --negative-sampling uniform
```

The protocol string the prep writes into its own metadata is
`project-cet-days1-4-history-day5-train-day6-val-day7-test`.
