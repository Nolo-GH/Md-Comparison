# Multi-Model Benchmarking Tool

## Overview
This project benchmarks and compares three large language models:
- Claude 3.5 Sonnet
- GPT-4o Mini
- Gemini 1.5 Flash

It evaluates models across reasoning, coding, summarization, instruction following, creativity, and safety tasks.

---

## Methodology
Each model was tested on the same set of prompts.
- Each task was run 3 times
- Metrics collected:
  - Response latency (ms)
  - Output length (tokens)
  - Task score (custom rubric)
  - Estimated cost per response

---

## Output Files
- `results.csv` → raw experimental data
- `summary.json` → aggregated model performance metrics

---

## How to Run
```bash
python Benchmark.py