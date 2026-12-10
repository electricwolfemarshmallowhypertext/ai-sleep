# GPT-2 sleep benchmark

The matched GPT-2 consolidation experiment fell short of the adaptive recall target across all three seeds. The five-arm follow-up found lower general-language perplexity with LayerNorm recalibration. Adaptive factual recall was 6.27% with and without recalibration.

## Matched consolidation comparison

The original Phase 5 fixed and adaptive schedules used identical measured model work within each seed. Both used consolidation alone. Recall is correct answers out of 2,000 held-out questions.

| Seed | Fixed recall | Adaptive recall | Adaptive gain | Forward-equivalent positions per arm |
| --- | ---: | ---: | ---: | ---: |
| 42 | 135 | 131 | −0.20 pp | 127,726 |
| 43 | 118 | 137 | +0.95 pp | 127,950 |
| 44 | 127 | 145 | +0.90 pp | 127,754 |

Adaptive averaged +0.55 percentage points. The adaptive target was a five-percentage-point advantage at matched work or at least 10% less work at matched recall. None of the three seeds met it.

## What the comparison establishes

The Phase 3 checkpoint trial restored 8 of 8 held-out answers for four facts. On 1,000 facts, the matched fixed schedule scored 380/6,000 (6.33%) and adaptive scored 413/6,000 (6.88%). The most-common-answer baseline was 7.00%. The four-fact trial established that recall could survive a reload. The fixed schedule had yet to demonstrate reliable learning at the full workload.

An audit of the saved higher-repeat adapters found 7.08% recall on exact questions included in training and 6.99% on held-out wordings for the same facts, weighting each fact equally. Weak recall was already present on practiced questions.

This benchmark establishes that the tested GPT-2 LoRA setup fell short of the adaptive target. GPT-2's capacity under other training setups and the effect of adaptive scheduling when factual learning is reliable remain open questions.

## Five-arm follow-up

Each seed column shows correct answers out of 2,000 held-out questions. The perplexity column is the arithmetic mean over the three seeds, and lower is better. Useful work includes inference, evaluation, and maintenance.

| Arm | Seed 42 | Seed 43 | Seed 44 | Pooled recall | Mean perplexity | Useful work per seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Static GPT-2 | 0 | 0 | 0 | 0/6,000 (0.00%) | 78.31 | 44,366 to 44,590 |
| B · Continuous consolidation | 128 | 116 | 138 | 382/6,000 (6.37%) | 74.81 | 136,366 to 136,590 |
| C · Fixed sleep + LayerNorm | 139 | 143 | 122 | 404/6,000 (6.73%) | 57.37 | 162,378 to 171,230 |
| D · Adaptive sleep + LayerNorm | 125 | 127 | 124 | 376/6,000 (6.27%) | 59.74 | 153,694 to 166,902 |
| E · Adaptive consolidation | 125 | 125 | 126 | 376/6,000 (6.27%) | 74.30 | 127,726 to 127,950 |

D used 20.3% to 30.4% more useful work than E and lowered regression perplexity by 16.9% to 22.7% across seeds. It retained 22 of 30 possible LayerNorm updates. C retained 27 of 30. The remaining cycles skipped LayerNorm after the LoRA candidate was rejected.

C and D had the same 21,600-token LoRA budget and different realized workload costs. They were outside the 1% compute-match tolerance on every seed. Adaptive used 2.5% to 7.8% less measured work and averaged 0.47 percentage points lower recall. The 10% work-saving target at matched recall was also unmet.

The archived five-arm run executed extra frozen forwards after scoring. The tables and comparisons here exclude those forwards. The current benchmark runner omits them. Archived total process times include that extra work.

Always guessing the most common color would score 7.00% on this dataset. The best pooled five-arm score was 6.73%. The 10-point new recall target and the five-point maximum drop on sampled earlier facts were unmet. The GPT-2 findings cover a synthetic factual task and an eight-passage general-language regression sample. The expansion criterion remains unmet.

## Method

- Each seed generates 1,000 fictional station and color assignments. Ten waves arrive in two 50-fact batches each. Each fact has three training wordings, a separate validation wording, and two final held-out wordings.
- The model gets a question and predicts the next token without retrieval or examples in the prompt. A correct answer means the highest-scoring token in the full vocabulary matches the assigned color.
- A stays static. B updates after each arrival batch. C updates at preset intervals. D and E use the same measured triggers, with a threshold of 300 approved question formulations. C and D use the same maintenance operations, and E isolates adaptive consolidation.
- B through E each spend 300 LoRA optimizer steps and 21,600 training tokens. The coverage sampler prioritizes facts with the fewest retained draws and cycles through their training wordings. A spends zero training tokens.
- C and D attempt 20 LayerNorm-only AdamW steps after a LoRA candidate passes validation. Calibration uses a separate language sample, a learning rate of 0.00001, and zero weight decay. A recalibration is retained when the fixed language probe loss improves and factual validation perplexity rises by at most 5%. Pruning is disabled because the saved LoRA adapter expects the original attention projection width.
- The work proxy adds padded forward positions and twice the training positions. Per-arm reports include inference and evaluation by phase, plus separate LoRA and LayerNorm training counts in the five-arm run. Extra maintenance and rejected candidates contribute to the measured workload. Elapsed time is reported separately.

The source defines the dataset generator, schedules, scoring rules, and calibration passages. [Benchmark](../benchmarks/sleep_benchmark.py) · [Calibration data](../benchmarks/maintenance_audit.py)

### Checkpoint reload

Before the benchmark, a fresh process restored 24 LoRA tensors and 50 LayerNorm tensors exactly from one combined checkpoint. The probe logits matched exactly. After the benchmark, the six final C/D checkpoints reproduced all 240 sampled held-out predictions and their reported regression perplexities.

## Reproduce locally

The reported run used Windows x64, Python 3.12.10, and four PyTorch CPU threads per worker. Use the branch containing this report to run the five-arm benchmark with measured workload costs. The run began from the same base GPT-2 snapshot for every arm and needs no trained checkpoint as input.

Install the versions used for the run from the repository root.

```powershell
py -3.12 -m pip install -e '.[training]' 'torch==2.12.1' 'transformers==5.12.1' 'peft==0.19.1' 'safetensors==0.8.0' 'huggingface-hub==1.20.0' 'tokenizers==0.22.2' 'numpy==2.4.6' 'scipy==1.17.1'
```

Use a local copy of `openai-community/gpt2` at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. To fetch it once while online, run the following.

```powershell
@'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="openai-community/gpt2",
    revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
    local_dir="hf-cache/gpt2-607a30d",
    allow_patterns=[
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer_config.json",
        "tokenizer.json",
    ],
)
'@ | py -3.12 -
```

The SHA-256 of the measured `model.safetensors` is `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`. Check it and run the benchmark offline. Use fresh output and checkpoint directories for a new run.

```powershell
$model = 'hf-cache/gpt2-607a30d'
$weights = Join-Path $model 'model.safetensors'
$expected = '248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'
if ((Get-FileHash -LiteralPath $weights -Algorithm SHA256).Hash -ne $expected) {
    throw 'GPT-2 weights do not match the benchmark snapshot'
}

$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$output = 'benchmarks/results/phase7-reproduction'
$checkpoints = 'checkpoints/phase7-reproduction'

foreach ($seed in 42, 43, 44) {
    py -3.12 benchmarks/sleep_benchmark.py --output $output --phase7 run --model-path $model --checkpoints $checkpoints --seed $seed --threads 4 --sampling coverage
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed for seed $seed" }
}
py -3.12 benchmarks/sleep_benchmark.py --output $output --phase7 summarize
if ($LASTEXITCODE -ne 0) { throw 'Benchmark summary failed' }
```

For the original matched consolidation comparison, use the same offline environment and a fresh set of output directories.

```powershell
$output = 'benchmarks/results/phase5-reproduction'
$checkpoints = 'checkpoints/phase5-reproduction'

foreach ($seed in 42, 43, 44) {
    py -3.12 benchmarks/sleep_benchmark.py --output $output run --model-path $model --checkpoints $checkpoints --seed $seed --threads 4 --sampling random
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed for seed $seed" }
}
py -3.12 benchmarks/sleep_benchmark.py --output $output summarize
if ($LASTEXITCODE -ne 0) { throw 'Benchmark summary failed' }
```

The generated `summary.json` contains per-seed recall, perplexity, and work totals. The per-arm reports include final predictions, rejected updates, and timing. The result, checkpoint, and model-cache directories are Git-ignored.
