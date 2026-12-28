# NL-to-SQL: Interpretable Natural Language to SQL Pipeline

A modular, interpretable pipeline that converts natural language questions into SQL queries using LLMs via Z.AI API (OpenAI SDK compatible).

## Features

| Requirement                               | Implementation                                                  |
| ----------------------------------------- | --------------------------------------------------------------- |
| Takes natural language questions as input | Web UI with question input and example queries                  |
| Reasons about the database schema         | Chain-of-thought prompting breaks down query logic step-by-step |
| Generates safe, efficient SQL             | LLM generates SQL with syntax verification and auto-correction  |
| Returns human-readable answers            | "In Plain English" section explains what the query does         |
| Shows its reasoning                       | Displays numbered reasoning steps for transparency              |
| Security hardened                         | Multi-layer prompt injection protection                         |

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Flask Web UI                            │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Security Layer                               │
│         (Input Validation, Prompt Injection Detection)          │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Pipeline Modules                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐           │
│  │   Schema     │→ │  Reasoning   │→ │     SQL      │           │
│  │  Processor   │  │   (CoT)      │  │  Generator   │           │
│  └──────────────┘  └──────────────┘  └──────────────┘           │
│                                              │                  │
│                                              ▼                  │
│                    ┌──────────────┐  ┌──────────────┐           │
│                    │   Answer     │← │   Verifier   │           │
│                    │  Generator   │  │ & Corrector  │           │
│                    └──────────────┘  └──────────────┘           │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
                    Z.AI API (OpenAI SDK Compatible)
                    (glm-4.7-flash)
```

### Pipeline Stages

1. **Security Validation** - Detects prompt injection attempts, sanitizes inputs
2. **Schema Processing** - Parses CREATE TABLE statements to understand database structure
3. **Chain-of-Thought Reasoning** - Breaks down the question into logical steps (tables needed, joins, filters, etc.)
4. **SQL Generation** - Generates SQL based on the reasoning
5. **Verification & Correction** - Validates syntax and schema references, auto-corrects errors
6. **Answer Generation** - Produces a human-readable explanation of what the query does

## Setup

**This project uses [uv](https://docs.astral.sh/uv/) for local development.** Dependencies are managed via `pyproject.toml` and `uv.lock`. A `requirements.txt` is included for Vercel deployment so `pip install` on Linux fetches the correct binary wheels (e.g. for `pydantic_core`).

1. **Install dependencies:**

   ```bash
   uv sync
   ```

2. **Configure Z.AI API key:**

   - Get your API key from: https://z.ai
   - Create a `.env` file:
     ```
     ZAI_API_KEY=your-Z.AI-api-key
     ```

3. **Run the application:**

   ```bash
   uv run python app.py
   ```

---

## Evaluation on Spider

The pipeline is scored on the whole [Spider 1.0](https://yale-lily.github.io/spider) dev set (1,034 questions over 20 databases), by execution, with Spider's official comparison.

| System | Model | Execution accuracy | 95 % CI | Queries that don't run | Run |
|---|---|---|---|---|---|
| Original pipeline (CoT → SQL → verify-and-correct) | Qwen2.5-Coder-7B-Instruct, vLLM, float16, temperature 0.1 | **66.4 %** (687 / 1,034) | 63.5–69.3 % | 68 (6.6 %) | Dec 2026, [results](results/spider/pipeline-qwen2.5-coder-7b/) |

**What the run shows:**
- **68 queries refer to columns or tables that don't exist,** such as `concert.attendance`. The verify-and-correct step changed the SQL on only 2 of 1,034 questions: it checks syntax against the schema text and never runs the query, so it can't see these errors.
- **The weakest database is `car_1`:** 32 % of its 92 questions are right.
- **Reference point:** the [OmniSQL paper](https://arxiv.org/abs/2503.02240) reports 73.4 % for the same model with its own prompt. The prompts differ, so this is context, not a like-for-like comparison.

**How it's scored:**
- **Every question counts.** Each gets one status: correct, wrong result, SQL error, timeout, no SQL, generation error or blocked by the input filter. Only "correct" scores.
- **The comparison is Spider's official code** ([test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval), vendored in `benchmarks/vendor/`). Results are compared as bags of rows, with columns in any order. Row order counts only when the gold query has `ORDER BY`.
- **Each predicted query first runs on a read-only connection with a 30-second limit,** because the official code opens the database read-write and can't stop a runaway query.
- **The Spider copy is checked before scoring.** Its `dev.json` must equal the official dev split ([xlangai/spider](https://huggingface.co/datasets/xlangai/spider)), and every gold query must run.

**Withdrawn:** earlier versions of this README showed 78 % execution match on 100 random questions with GLM-4.7-flash. That harness counted only queries that ran, which raised the score, and sorted rows before comparing, so it never checked `ORDER BY`. The number is withdrawn.

### Reproduce

The evaluation runs on a Kaggle GPU kernel (two T4s):

```bash
kaggle/package_code.sh                                   # the committed code, as dataset <owner>/nl2sql-src
kaggle datasets version -p dist/nl2sql-src -m "code"     # `kaggle datasets create` the first time
kaggle kernels push -p kaggle/spider_eval --accelerator NvidiaTeslaT4
```

It works with any OpenAI-compatible endpoint too:

```bash
LLM_BASE_URL=http://localhost:8000/v1 LLM_API_KEY=EMPTY MODEL_NAME=Qwen/Qwen2.5-Coder-7B-Instruct \
  python -m benchmarks.run_spider --spider-dir <spider_data> --out <folder> --workers 16
```

Outputs: `summary.json` (accuracy, interval, counts by status, settings) and `per_question.csv` (gold and predicted SQL, status and time for every question).

### Evaluation code

```
benchmarks/
├── run_spider.py           # runs a system on every dev question, writes the results
├── scoring.py              # read-only, time-limited run, then the official comparison
├── spider_check.py         # a Spider copy against the official split; gold queries run
├── core/data_loader.py     # dev set and the schema text the pipeline sees
└── vendor/test_suite_sql_eval/   # Spider's official comparison (Apache-2.0)
kaggle/spider_eval/         # the GPU kernel: vLLM, checks, smoke test, full run
results/spider/             # committed results
```

## Tech Stack

- **Backend:** Python, Flask
- **LLM:** any OpenAI-compatible endpoint: glm-4.7-flash on Z.AI by default; evaluated with Qwen2.5-Coder-7B-Instruct on vLLM
- **SQL Parsing:** sqlparse
- **Frontend:** Vanilla HTML/CSS/JavaScript
- **Security:** Multi-layer prompt injection detection

## Project Structure

```
├── app.py                  # Flask application entry point
├── config.py               # Configuration management
├── security.py             # Input validation & sanitization
├── pipeline/
│   ├── core.py             # Pipeline orchestration
│   ├── schema_processor.py # Schema parsing
│   ├── reasoning.py        # Chain-of-thought reasoning
│   ├── sql_generator.py    # SQL generation
│   ├── verifier.py         # Validation & correction
│   └── answer_generator.py # Natural language explanation
├── benchmarks/             # Spider evaluation (see above)
├── kaggle/                 # Kaggle kernels for the evaluation
├── results/                # Committed evaluation results
├── tests/                  # Unit tests
├── utils/
│   └── openai_client.py      # OpenAI SDK client for Z.AI API
├── templates/
│   └── index.html          # Web interface
└── static/
    └── styles.css          # UI styling
```

## Why No SQL Execution in UI?

We intentionally designed this as a **query generation** tool rather than an execution engine:

1. **Security** - Executing arbitrary SQL poses significant risks
2. **Flexibility** - Users can review/modify SQL before running on their databases
3. **Database Agnostic** - Works with any SQL dialect without needing connections
4. **Educational Focus** - Transparent reasoning helps users understand SQL
