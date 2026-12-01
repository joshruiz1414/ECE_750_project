# Adaptive Knorm KV Cache Compression

An experimental, inference-only controller that selects a Knorm cache removal ratio from the distribution of Knorm importance scores. The project does not assume that adaptivity improves quality. It records generated answers and efficiency measurements so that claim can be evaluated.

## Current KVPress integration

This implementation follows the current upstream API inspected for this scaffold:

- `BasePress` provides a forward hook that runs at prefill, calls `compress(module, hidden_states, keys, values, attentions, kwargs)`, and updates the cache.
- `ScorerPress` defines score-based pruning; scores have shape `[batch, kv_heads, sequence]` and keys have shape `[batch, kv_heads, sequence, head_dim]`.
- `KnormPress.score` returns `-keys.norm(dim=-1)`, where a higher score means the entry is more important.

References: [KVPress BasePress](https://github.com/NVIDIA/kvpress/blob/main/kvpress/presses/base_press.py), [ScorerPress](https://github.com/NVIDIA/kvpress/blob/main/kvpress/presses/scorer_press.py), and [KnormPress](https://github.com/NVIDIA/kvpress/blob/main/kvpress/presses/knorm_press.py). The upstream package can change; install and run the sanity check in the target environment before an experiment.

`AdaptiveKnormPress` subclasses `ScorerPress`, reuses Knorm scoring, computes a normalized gap at the 50% pruning boundary, and selects a configured ratio per transformer layer. The normalized gap is the adjacent score difference divided by the standard deviation across the layer's batch and KV heads. It logs the selected removal ratio, gap, layer, and before/after cache lengths.

## Setup

Use Python 3.10 or newer. Install a PyTorch wheel compatible with the local CUDA driver first, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The model is gated on Hugging Face. Accept its model terms and authenticate with `hf auth login` before loading it. The configured target is one GPU (`cuda:0`), FP16, batch size one. Long examples are capped at 16,384 prompt tokens in the current runner; adjust this to fit GPU memory.

## Run experiments

Use `--compression 0` for the full-cache reference, or select a fixed Knorm ratio:

```bash
python scripts/run_baseline.py --compression 0
python scripts/run_baseline.py --compression 0.25
python scripts/run_baseline.py --compression 0.50
python scripts/run_baseline.py --compression 0.75
```

Results are saved as JSONL under `results/`. Each row includes prediction, reference, exact match, token F1, latency, throughput, and peak allocated GPU memory. Warmups are excluded from measured timings; latency reports the mean and standard deviation across configured timing runs. CUDA is synchronized around each timed generation.

### Calibration and adaptive run

Thresholds intentionally start unset. Run calibration on the separate `data/calibration.jsonl` split:

```bash
python scripts/calibrate.py
```

This first calibrator proposes the 50th and 80th percentiles of layer-level score gaps. Those are initialization values only: they are not quality-optimized and must be reviewed against fixed-ratio answer quality on calibration data. Copy the resulting values from `results/calibration_thresholds.json` to `adaptive.medium_threshold` and `adaptive.high_threshold` in `config.yaml`. Then run:

```bash
python scripts/run_adaptive.py
python scripts/evaluate.py
```

The adaptive command saves per-example answers and per-layer controller statistics. `evaluate.py` aggregates only result files that exist; it never fills missing measurements with illustrative values. Use a held-out JSONL file with the same `id`, `context`, `question`, and `answer` fields via `--dataset` for final evaluation. Do not use calibration examples as the held-out evaluation set.

## Limitations and interpretation

- The first controller is per-layer and makes its decision from that layer's prefill scores. It probes separation at the middle candidate (50%) boundary.
- The initial quantile calibrator uses score-gap quantiles, not answer correctness. An experiment should compare all fixed ratios on calibration data and may replace the quantile thresholds with quality-informed thresholds before freezing them.
- A gap is only a proxy for whether pruning is safe. It can miss an important low-scoring token or fail to recognize redundant context.
- GPU memory is peak allocated memory for the measured generation and includes model weights and temporary allocations; compare runs on the same device and setup.
- `data/sample.jsonl` is only a pipeline sanity dataset. LooGLE or another long-context dataset can be provided as JSONL without changing compression logic.
- No benchmark results are included. Treat all claims about quality, memory savings, and speed as unknown until the runs complete.

## Sanity check

After calibration and model access are configured, run:

```bash
python scripts/sanity_check.py
```

It checks CUDA availability, reports the first GPU, loads the model, runs adaptive compression on one small example, and confirms that layer statistics were recorded. It does not download or prepare a long-context dataset.
