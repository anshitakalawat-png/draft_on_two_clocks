# Drafts on Two Clocks

## Reproduce the public comparison

Use one hosted Google Colab Tesla T4. From this directory, run `python setup.py` in a fresh runtime. This verifies the GPU and the pinned environment. When necessary it runs the participant installer in `benchmark/`, which removes TorchAudio and installs the pinned packages. There are no additional dependencies. The first model load requires network access.

Run the following command from the same directory after setup.

```bash
python validate.py
```

It loads the pinned FP16 Qwen2.5-1.5B base model with SDPA, checks the official canary, compares optimized logits to isolated greedy execution, and runs three trials per variant on each public workload. It writes [results/practice.json](results/practice.json). Preserve any previous results separately before rerunning. A failed check stops the command. Use only a completed run with passing checks.

## Code map

| Entry | Purpose |
| --- | --- |
| `submission.py` → `make_engine` | Judge entry point. Each call builds fresh request and cache state. |
| `Engine.step`, `Engine._select`, `V6._select` | FIFO admission, decode selection, one prompt chunk per step and synchronous greedy commits. |
| `Engine._restore`, `Engine._store` | Matching prompt prefixes and request-owned KV state. |
| `Decoder`, `SplitEngine` | Segmented CUDA graph decode with attention over the current KV length. |
| `SegmentedPrompt`, `Probe`, `OneTail` | Graph replay for full prompt chunks and eligible one-position remainders. |
| `practice.py` | Local baseline, isolated references, release times and callback timestamps. |

The local baseline advances all ready decoders and one prompt chunk in FIFO order with the full model and no shared prefix cache. The ablation uses eager prefill. Optimized enables graph replay during prefill. Both use the same segmented decoder, scheduler, prefix policy and intermediate projection policy.

## Evidence and checks

- `results/measurements.csv` contains six rows. Exact counts pool all three trials for each workload and variant. Peak allocated MiB is the maximum across trials. Times and counters are medians across trials. Burst has no steady-stream metric.
- `results/review.json` records per-trial metrics. Pressure uses nearest-rank p95 over the four steady streams' individual maximum consecutive-token gaps. The all-stream worst gap is a separate diagnostic.
- `results/checkpoint_*.json` includes the per-run counters, callback times and factory duration. Factory setup and warmup are excluded from replay timing. Public timings are local to the practice driver. Official scoring uses the judge's private replays.
- `python audit.py` checks the saved trials, arrivals, token IDs, counters and summaries offline. It requires the corresponding checkpoint and saved isolated references.
- `python practice.py --smoke` runs small T4 checks including prefix reuse and a queue.
- `python live.py` runs two fresh public-derived mini workloads and prints timestamps and counters. For compatible tokenized judge inputs, use `python live.py --inputs path/to/inputs.json` with burst and pressure arrays. The live run writes to `local_runs/` separately.

## Sources

The challenge organizers supplied the participant environment files in `benchmark/`, the public workload definitions used for `public-inputs.json` and the Qwen canary in `public_oracle.json`. The model uses Hugging Face Transformers and PyTorch. See the team's report for contributions, reuse and AI-assisted coding disclosures.
