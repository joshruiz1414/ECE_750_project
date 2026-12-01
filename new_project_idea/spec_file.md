# Adaptive Knorm KV-Cache Compression

## 1. Project Overview

This project investigates whether the compression ratio of **Knorm KV-cache compression** can be selected dynamically based on the distribution of Knorm importance scores.

The project uses an existing pretrained LLM and the **KVPress** framework. The goal is **not** to create a completely new KV-cache compression algorithm or train a neural network. Instead, we will modify the behavior of Knorm by adding a lightweight controller that examines Knorm's importance scores and chooses an appropriate compression ratio.

### Core idea

Standard fixed-ratio Knorm:

```text
Input context
     ↓
Calculate Knorm importance scores
     ↓
Always remove X%
     ↓
Generate answer
```

Our proposed adaptive Knorm:

```text
Input context
     ↓
Calculate Knorm importance scores
     ↓
Analyze score distribution
     ↓
Choose compression ratio
     ↓
Remove low-importance KV entries
     ↓
Generate answer
```

The adaptive controller should choose between a small set of predefined compression ratios, initially:

- 25% compression
- 50% compression
- 75% compression

Here, **compression ratio means the fraction of KV entries removed**.

Therefore:

- 25% compression → retain 75%
- 50% compression → retain 50%
- 75% compression → retain 25%

---

# 2. Research Question

The primary research question is:

> **Can the distribution of Knorm importance scores be used to dynamically select a compression ratio that provides a better quality/efficiency tradeoff than using a fixed compression ratio?**

### Hypothesis

If Knorm importance scores have a clear separation between important and unimportant tokens, aggressive compression should be safer.

If importance scores are more evenly distributed, aggressive compression may remove information that is useful to the model.

Therefore:

```text
Strong score separation
        ↓
Higher confidence
        ↓
More aggressive compression
```

while:

```text
Weak score separation
        ↓
Lower confidence
        ↓
More conservative compression
```

---

# 3. Important Scope

This is an experimental research project.

Do **not** claim that adaptive KV-cache compression itself is novel. Adaptive KV compression and layer-aware compression already exist in the literature.

The narrower contribution being investigated is:

> **A lightweight score-distribution-based controller for selecting the compression ratio of Knorm.**

The project should determine experimentally whether this specific approach is useful.

Do not introduce unnecessary machine learning, neural networks, retraining, or multi-GPU infrastructure.

---

# 4. Target Environment

The project should initially target:

```text
GPU:
NVIDIA RTX 3070 8GB

Framework:
PyTorch

Model:
meta-llama/Llama-3.2-1B-Instruct

Compression framework:
KVPress

Precision:
FP16

Batch size:
1

Device:
cuda:0
```

The implementation must be designed to run on a single RTX 3070 8GB GPU.

Avoid requiring multiple GPUs.

For long-context experiments, start around 8K–16K tokens if memory becomes a limitation. Longer contexts can be tested if the GPU allows them.

---

# 5. Expected Repository Structure

Use a structure similar to:

```text
adaptive-kvpress/
│
├── README.md
├── requirements.txt
├── config.yaml
│
├── adaptive_kvpress/
│   ├── __init__.py
│   ├── model.py
│   ├── adaptive_knorm.py
│   ├── baseline.py
│   ├── inference.py
│   └── metrics.py
│
├── scripts/
│   ├── sanity_check.py
│   ├── run_baseline.py
│   ├── run_adaptive.py
│   └── evaluate.py
│
├── data/
│   └── sample.jsonl
│
└── results/
```

The implementation may modify this structure if necessary, but keep the project organized into:

- compression logic
- model/inference logic
- baselines
- evaluation
- experiment scripts
- configuration
- results

---

# 6. Dependencies

Use compatible versions of:

```text
torch
transformers
kvpress
accelerate
datasets
numpy
pandas
rouge
pyyaml
tqdm
```

Before implementing against KVPress, inspect the installed/current KVPress API rather than assuming function signatures.

In particular, verify:

- `BasePress`
- `KnormPress`
- compression hooks
- expected tensor shapes
- how KVPress integrates with Transformers
- whether the installed version has changed its API

Do not rewrite KVPress or Transformers unnecessarily.

---

# 7. Baseline Methods

The project must include several baselines.

## Baseline 1 — No Compression

Run the model normally with the full KV cache.

This provides the quality and memory reference point.

Conceptually:

```text
Full KV cache
↓
Generate answer
```

---

## Baseline 2 — Fixed 25% Knorm

Use Knorm with:

```text
compression_ratio = 0.25
```

---

## Baseline 3 — Fixed 50% Knorm

Use:

```text
compression_ratio = 0.50
```

---

## Baseline 4 — Fixed 75% Knorm

Use:

```text
compression_ratio = 0.75
```

---

# 8. Proposed Method — Adaptive Knorm

Implement a new compressor called something like:

```python
AdaptiveKnormPress
```

It should be compatible with the KVPress architecture.

The compressor should fundamentally perform:

```text
1. Calculate Knorm importance scores.
2. Analyze the distribution of those scores.
3. Determine how clearly the scores separate.
4. Select one of the predefined compression ratios.
5. Keep the highest-scoring KV entries.
6. Discard the rest.
7. Record statistics for later analysis.
```

Do not modify the underlying model architecture.

---

# 9. Knorm Importance Scores

Knorm should be used as the basis for importance scoring.

The implementation should verify the actual KVPress implementation, but Knorm conceptually uses the norm of the key vectors as an importance measure.

Conceptually:

```python
scores = -keys.norm(dim=-1)
```

or the equivalent implementation used by the installed KVPress version.

The adaptive method should reuse the same scoring logic rather than inventing a completely different importance metric.

---

# 10. Score Distribution Analysis

The first version should use a simple score-separation metric.

The controller should investigate how separated the scores are around a candidate compression boundary.

For example, if choosing 50% compression:

```text
Sorted scores:

HIGH
0.95
0.94
0.93
...
0.82
---------------- candidate boundary
0.41
0.38
0.35
...
0.10
LOW
```

The large gap around the boundary suggests that the model has a clear distinction between high-importance and low-importance entries.

By contrast:

```text
0.81
0.80
0.79
0.78
0.77
0.76
0.75
0.74
0.73
```

has no obvious separation.

The first implementation should therefore calculate a normalized score gap around the candidate pruning boundary.

Do not make the first implementation unnecessarily complicated.

---

# 11. Adaptive Decision Rule

Initially use three compression choices:

```text
25%
50%
75%
```

The controller should choose among them.

A conceptual rule is:

```python
if score_separation >= HIGH_THRESHOLD:
    compression = 0.75

elif score_separation >= MEDIUM_THRESHOLD:
    compression = 0.50

else:
    compression = 0.25
```

The exact thresholds should **not** simply be arbitrary hard-coded numbers.

They should be determined through a calibration experiment.

---

# 12. Threshold Calibration

Create a calibration process using a separate calibration dataset.

The calibration process should examine examples and determine reasonable thresholds for:

```text
HIGH separation
MEDIUM separation
LOW separation
```

The calibration data must not be used as the final evaluation data.

A simple initial approach:

1. Run Knorm on calibration examples.
2. Calculate the score-separation metric.
3. Record the metric and the desired compression level.
4. Examine the relationship between separation and quality.
5. Select thresholds that provide a reasonable quality/efficiency tradeoff.

If a fully automatic threshold-selection method is implemented, document exactly how it works.

Do not tune thresholds on the final test set.

---

# 13. Important Implementation Detail: Per-Layer Behavior

The initial implementation should decide whether the compression ratio is selected:

```text
per request
```

or:

```text
per transformer layer
```

Prefer **per-layer adaptive selection** if this can be implemented cleanly through the KVPress API.

However, the first working implementation should prioritize correctness and simplicity.

If per-layer adaptation introduces significant complexity or API problems, implement request-level adaptation first and document this limitation.

The project should eventually investigate whether different layers have different score distributions.

Do not claim layer-wise novelty because existing methods already explore layer-dependent compression.

---

# 14. Required Logging

The adaptive compressor should record statistics for each experiment.

At minimum log:

```text
compression ratio selected
score separation
number of KV entries before compression
number of KV entries after compression
retention ratio
layer index
```

Example:

```text
Layer 0:
    score_gap = 0.42
    compression = 0.50
    tokens_before = 8192
    tokens_after = 4096

Layer 1:
    score_gap = 0.18
    compression = 0.25
    tokens_before = 8192
    tokens_after = 6144
```

Store these statistics in a structured format such as JSON or CSV.

---

# 15. Dataset

The project should support two stages of evaluation.

## Stage 1 — Small Sanity Dataset

Create a small JSONL dataset for testing.

Example:

```json
{"id": "1", "context": "...", "question": "...", "answer": "..."}
{"id": "2", "context": "...", "question": "...", "answer": "..."}
```

This dataset is only for verifying that the entire pipeline works.

---

## Stage 2 — Long-Context Evaluation

Use a real long-context QA dataset.

A suitable candidate is:

```text
LooGLE shortdep_qa
```

The implementation should be modular enough that another long-context QA dataset can be substituted.

Do not hard-code the project to one dataset.

---

# 16. Evaluation Metrics

The project must evaluate both **quality** and **efficiency**.

## Quality Metrics

Depending on dataset availability, use:

- Exact Match where appropriate
- token-level F1 where appropriate
- ROUGE where appropriate

The evaluation code should preserve the model's generated answer and reference answer.

Do not rely only on latency.

---

# 17. Efficiency Metrics

Measure:

### Compression

```text
compression ratio
KV entries before
KV entries after
```

### GPU memory

Measure peak GPU memory using PyTorch:

```python
torch.cuda.max_memory_allocated()
```

or an appropriate equivalent.

Report memory in MB or GB.

### Latency

Measure:

```text
prompt/context processing time
generation time
total inference time
```

Use CUDA synchronization when measuring GPU execution time:

```python
torch.cuda.synchronize()
```

to avoid inaccurate timings caused by asynchronous CUDA execution.

### Throughput

If practical, report:

```text
tokens / second
```

---

# 18. Main Experiment

The main comparison should be:

```text
Full KV cache
        VS
Fixed 25% Knorm
        VS
Fixed 50% Knorm
        VS
Fixed 75% Knorm
        VS
Adaptive Knorm
```

For every method report:

```text
Quality
Memory
Latency
Compression
```

The main result should be a quality-vs-efficiency comparison.

---

# 19. Expected Result

The project does NOT assume that adaptive Knorm will win.

The experiment should determine whether it works.

A successful result might look conceptually like:

```text
                 Quality
                    ↑
                    |
 No compression    |       ●
                    |
 Adaptive Knorm    |     ●
                    |
 Fixed 25%        |    ●
                    |
 Fixed 50%       |  ●
                    |
 Fixed 75%      | ●
                    +----------------→ Efficiency
```

The desired behavior is for adaptive Knorm to obtain a better tradeoff rather than simply maximizing compression.

For example:

```text
Fixed 75%
→ excellent memory savings
→ noticeable quality loss

Fixed 25%
→ good quality
→ limited memory savings

Adaptive
→ preserves quality when necessary
→ compresses aggressively when safe
```

---

# 20. Important Experimental Fairness Rules

All methods must use:

- the same model
- the same dataset
- the same prompts
- the same generation parameters
- the same GPU
- the same precision
- the same batch size

Only the compression method should change.

Use deterministic generation when possible for quality comparisons:

```text
temperature = 0
do_sample = False
```

unless the dataset or model requires another setup.

---

# 21. Repeated Runs

GPU timing can be noisy.

The evaluation system should support:

```text
warm-up runs
multiple timing runs
mean latency
standard deviation
```

Do not include model-loading time in the primary inference latency measurement unless explicitly reported separately.

Report both if useful:

```text
Model loading time
Inference time
```

---

# 22. Experiment Configuration

Use a YAML configuration file rather than hard-coding parameters throughout the code.

Example:

```yaml
model:
  name: "meta-llama/Llama-3.2-1B-Instruct"
  device: "cuda:0"
  dtype: "float16"

compression:
  candidate_ratios:
    - 0.25
    - 0.50
    - 0.75

adaptive:
  enabled: true
  high_threshold: null
  medium_threshold: null

evaluation:
  max_new_tokens: 128
  temperature: 0.0
  batch_size: 1
```

Thresholds should eventually be populated by calibration.

---

# 23. Sanity Check Script

Implement:

```text
scripts/sanity_check.py
```

It should verify:

1. CUDA is available.
2. The expected GPU is available.
3. The model can load.
4. KVPress can load.
5. Knorm can run.
6. Adaptive Knorm can run.
7. A small sample can be compressed.
8. The model can generate an answer.
9. Compression statistics are produced.

The sanity check should be runnable with a simple command such as:

```bash
python scripts/sanity_check.py
```

---

# 24. Baseline Script

Implement:

```text
scripts/run_baseline.py
```

It should allow:

```bash
python scripts/run_baseline.py --compression 0.50
```

and:

```bash
python scripts/run_baseline.py --compression 0.25
python scripts/run_baseline.py --compression 0.75
```

It should save results to the `results/` directory.

---

# 25. Adaptive Script

Implement:

```text
scripts/run_adaptive.py
```

It should run the AdaptiveKnormPress implementation.

Example:

```bash
python scripts/run_adaptive.py
```

It should save:

- generated answers
- selected compression ratios
- score statistics
- latency
- memory
- other relevant metrics

---

# 26. Evaluation Script

Implement:

```text
scripts/evaluate.py
```

It should read saved experiment results and generate a comparison.

Example:

```text
Method              Quality    Memory    Latency
------------------------------------------------
No compression      92.1%      8.0 GB   1.00 s
Knorm 25%           91.4%      6.2 GB   0.91 s
Knorm 50%           89.8%      4.5 GB   0.78 s
Knorm 75%           84.2%      3.0 GB   0.65 s
Adaptive Knorm      90.8%      4.7 GB   0.80 s
```

The numbers above are illustrative only.

Never fabricate experimental results.

---

# 27. Code Quality Requirements

The implementation should:

- use type hints where practical
- use clear function/class names
- avoid duplicated code
- use configuration files
- provide useful error messages
- document important algorithms
- keep compression logic separate from evaluation logic
- avoid unnecessary global state
- avoid unnecessary modifications to third-party packages

Do not copy the entire KVPress source code into the project.

Prefer subclassing or wrapping the appropriate KVPress class.

---

# 28. Important API Requirement

Before implementing the compressor, inspect the actual installed/current KVPress source.

Do not assume an API from an older version.

In particular verify:

```text
BasePress
KnormPress
compress()
tensor shapes
layer handling
attention implementation
```

The implementation must work with the actual installed version.

If the current KVPress API differs from this specification, adapt the implementation while preserving the research idea.

---

# 29. Do Not Over-Engineer the First Version

The first milestone should be:

```text
Llama
  ↓
Knorm
  ↓
score gap
  ↓
choose 25/50/75%
  ↓
compress
  ↓
generate answer
```

Do not initially implement:

- neural networks
- reinforcement learning
- complex clustering
- distributed training
- multi-GPU execution
- custom CUDA kernels
- retraining Llama
- complicated optimization algorithms

These can be considered only if the basic experiment works.

---

# 30. Development Milestones

## Milestone 1

Get the environment working.

```text
Model loads
KVPress loads
GPU works
```

## Milestone 2

Run standard Knorm.

```text
25%
50%
75%
```

## Milestone 3

Implement AdaptiveKnormPress.

```text
score calculation
↓
score separation
↓
compression decision
```

## Milestone 4

Create calibration experiment.

```text
calibration data
↓
threshold selection
```

## Milestone 5

Run held-out evaluation.

```text
fixed Knorm
vs
adaptive Knorm
```

## Milestone 6

Measure:

```text
quality
memory
latency
compression
```

## Milestone 7

Produce plots and tables.

---

# 31. Expected Deliverables

The final project should contain:

### Code

```text
AdaptiveKnormPress
baseline implementations
inference pipeline
evaluation pipeline
metrics
```

### Experiments

```text
No compression
Knorm 25%
Knorm 50%
Knorm 75%
Adaptive Knorm
```

### Results

At minimum:

```text
quality comparison
memory comparison
latency comparison
compression comparison
adaptive decision statistics
```

### Analysis

Explain:

1. When does Adaptive Knorm select aggressive compression?
2. When does it select conservative compression?
3. Does score separation correlate with answer quality?
4. Does adaptive compression outperform a fixed compression ratio?
5. What is the memory saving?
6. What is the latency improvement?
7. What are the limitations?

---

# 32. Key Research Analysis

The most interesting analysis is not simply:

> "Adaptive Knorm is faster."

Instead investigate:

> **Why did the adaptive controller choose a particular compression ratio?**

For example:

```text
Question 1
Score separation = high
Selected ratio = 75%

Question 2
Score separation = medium
Selected ratio = 50%

Question 3
Score separation = low
Selected ratio = 25%
```

Then determine whether these decisions actually correspond to better or worse quality.

This helps determine whether the score distribution is a useful signal for deciding compression strength.

---

# 33. Potential Failure Cases

The implementation should explicitly test situations where:

### Failure Case 1

Scores are well separated, but an important token happens to receive a low score.

Result:

```text
Aggressive compression
→ important information removed
→ quality decreases
```

### Failure Case 2

Scores are poorly separated, but the context actually contains lots of redundant information.

Result:

```text
Conservative compression
→ unnecessary memory usage
```

### Failure Case 3

The score distribution looks different across layers.

This may suggest that a single global compression decision is insufficient.

These failure cases are important for the final discussion.

---

# 34. Possible Future Extensions

Only after the basic implementation works, consider:

### Per-layer adaptive compression

Different layers choose different compression ratios.

```text
Layer 0 → 25%
Layer 1 → 50%
Layer 2 → 75%
...
```

### More compression choices

For example:

```text
10%
25%
50%
75%
90%
```

### Better score-distribution metrics

Potential alternatives:

- percentile gap
- standard deviation
- coefficient of variation
- entropy
- Gini coefficient
- largest gap in sorted scores

These should be treated as experiments rather than automatically adding all of them.

---

# 35. Important Final Principle

The project should remain focused on one clear idea:

> **Use Knorm's importance-score distribution as a signal for deciding how aggressively to compress the KV cache.**

The goal is not to build the most complicated compressor.

The goal is to determine whether this simple adaptive mechanism can improve the tradeoff between:

```text
              Quality
                 ↕
Memory ←──── Adaptive Knorm ────→ Speed
```

A negative result is acceptable.

If experiments show that score separation does not reliably predict the appropriate compression ratio, that is still a useful research finding.

---

# 36. Instructions to the Coding AI

When implementing this project:

1. **Inspect the current KVPress API first.**
2. Do not assume old API signatures.
3. Implement one file at a time.
4. Keep each implementation testable.
5. Do not change unrelated project files unnecessarily.
6. Explain any important API decisions.
7. Run a small sanity test after implementing the core compressor.
8. Never fabricate benchmark results.
9. Do not claim the method is definitively novel.
10. Preserve the distinction between:
   - compression ratio
   - retention ratio
   - importance score
   - score separation
11. Keep the first implementation simple.
12. Only introduce additional complexity if experiments justify it.

The final code should be runnable on a single RTX 3070 8GB GPU and should produce reproducible experimental results.