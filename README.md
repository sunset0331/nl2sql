# NL-to-SQL: Interpretable Natural Language to SQL Pipeline

[![tests](https://github.com/sunset0331/nl2sql/actions/workflows/tests.yml/badge.svg)](https://github.com/sunset0331/nl2sql/actions/workflows/tests.yml)

A modular, interpretable pipeline that converts natural language questions into SQL queries using LLMs via Z.AI API (OpenAI SDK compatible).

It also includes a [SQL agent](#sql-agent) that explores the database with tools and tests its query before answering. Its tools also run as an [MCP server](#mcp-server), so any MCP client (Claude Code, Cursor, VS Code and others) can use them.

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

## SQL Agent

`agent/` answers a question about a SQLite database by working with the database itself. It looks up the tables it needs, checks how values are stored, runs draft queries, and submits a query only once it runs. On Spider dev it scores **72.2 %** with a 7B open model ([results](#evaluation-on-spider)).

```
question + one line per table
            │
            ▼
      ┌───────────┐   tool call    ┌─────────────────────────────────┐
      │   model   │ ─────────────▶ │ list_tables    describe_table   │
      │           │ ◀───────────── │ find_values    run_sql          │
      └───────────┘    result      └─────────────────────────────────┘
            │
            │ submit_sql: run first, accepted only if it runs
            ▼
   SQL + its result + the full trace
```

| Tool | What the model gets back |
|---|---|
| `list_tables` | every table with its columns and foreign keys |
| `describe_table` | one table's column types, keys, row count and sample rows |
| `find_values` | how a value is stored, e.g. `'France'` or `'FR'` |
| `run_sql` | the first 20 rows of a read-only query, or its error |
| `submit_sql` | the final answer: it runs first, and is accepted only if it runs |

- **Read-only by construction.** Every query passes three guards. sqlglot must parse exactly one `SELECT` (or `UNION`/`INTERSECT`/`EXCEPT`) with no write clauses. A SQLite authorizer allows only reads, so the engine refuses a write even if one got past the parser. The database is opened read-only, with a time limit and a row cap.
- **Works with any OpenAI-compatible model.** It reads native tool calls, and also calls written as JSON in the reply text, which is how Qwen2.5-Coder-7B writes them.
- **Every step is traced:** tool, arguments, output, time and tokens.
- **Tested without a model:** the loop, tools and guards are covered by unit tests with a scripted model.

```bash
LLM_BASE_URL=http://localhost:8000/v1 LLM_API_KEY=EMPTY MODEL_NAME=Qwen/Qwen2.5-Coder-7B-Instruct \
  python -m agent --db path/to/file.sqlite "What is the average, minimum, and maximum age of all singers from France?"
```

A trace from the Spider run (`concert_singer`, question 4):

```
1. find_values(table='singer', column='Country', text='')
   values containing '': 'Netherlands', 'United States', 'France'
2. run_sql(sql="SELECT AVG(Age) AS avg_age, MIN(Age) AS min_age, MAX(Age) AS max_age FROM singer WHERE Country = 'France'")
   avg_age | min_age | max_age
   34.5 | 25 | 43
   (1 rows)
3. submit_sql(sql="SELECT AVG(Age) AS avg_age, MIN(Age) AS min_age, MAX(Age) AS max_age FROM singer WHERE Country = 'France'")
   submitted:
   avg_age | min_age | max_age
   34.5 | 25 | 43
   (1 rows)
```

Add `--json` for the full trace. Without the variables it uses the Z.AI settings from `.env`.

### Web demo

Run `uv run python app.py` and open http://localhost:5000/agent. On macOS, if AirPlay Receiver holds port 5000, start it with `PORT=5050` and use that port. Pick an example question or type one. Each step appears as the agent takes it (tool, SQL, output), then the final SQL with its result table.

With the default model, Z.AI's glm-4.7-flash, all six example questions return the correct result. Each takes 2 or 3 model calls and 5 to 10 seconds.

- **The bundled database is Chinook,** a fictional music store (11 tables, MIT licensed, in `demo/databases/`). To add another, add a folder with its `.sqlite` file and a `demo.json` (title, description, example questions).
- **Built for a public page:**
  - bundled databases only, with no uploads;
  - questions up to 300 characters;
  - 10 questions per visitor per 10 minutes;
  - 8 model calls per question.

  Model errors are logged, and the page shows a plain message.
- **`/agent?q=...` asks a question on load,** so a question can be shared as a link.
- **It uses the app's model settings** from `.env`.

### MCP server

The agent's read-only tools also run as an [MCP](https://modelcontextprotocol.io) server. Any MCP client can then explore a SQLite database and query it: Claude Code, Claude Desktop, Cursor, VS Code (Copilot agent mode), Gemini CLI and others. The client's own model does the reasoning, so this needs no API key.

```bash
uv run python -m agent.mcp_server --db demo/databases/chinook/chinook.sqlite
```

- **Tools:** `list_tables`, `describe_table`, `find_values` and `run_sql`. This is the agent's own code, behind the same three guards (parser, SQLite authorizer, read-only file). Each tool is marked read-only. A refused or failing query comes back as an error result the model can read and fix.
- **Resources:** `db://schema` (every table, one line each) and `db://tables/{table}`.
- **Prompt:** `answer_question`, the agent's way of working, for the client's model.
- **One database per server, over stdio.** `--timeout` and `--max-rows` set the query limits (default 10 s and 200 rows).

The client starts the server on your machine. To add it:

**Claude Code:**

```bash
claude mcp add nl2sql -- uv run --directory /path/to/nl2sql python -m agent.mcp_server --db demo/databases/chinook/chinook.sqlite
```

**Claude Desktop, Cursor and Gemini CLI** share one format. It goes in `claude_desktop_config.json`, `~/.cursor/mcp.json` or `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "nl2sql": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/nl2sql", "python", "-m", "agent.mcp_server",
               "--db", "demo/databases/chinook/chinook.sqlite"]
    }
  }
}
```

**VS Code**, in `.vscode/mcp.json`:

```json
{
  "servers": {
    "nl2sql": {
      "type": "stdio",
      "command": "uv",
      "args": ["run", "--directory", "/path/to/nl2sql", "python", "-m", "agent.mcp_server",
               "--db", "demo/databases/chinook/chinook.sqlite"]
    }
  }
}
```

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

   The pipeline is at http://localhost:5000 and the agent demo is at http://localhost:5000/agent.

### Run with Docker

```bash
docker build -t nl2sql .
docker run -p 8000:8000 -e ZAI_API_KEY=your-Z.AI-api-key nl2sql
```

Then open http://localhost:8000/agent. Without a key the pages still load, and questions get a clear 503 ("the demo's model is not configured"). Any OpenAI-compatible endpoint works through `LLM_BASE_URL`, `LLM_API_KEY` and `MODEL_NAME`. The image runs gunicorn with threads in one process, because the agent streams its steps and the per-visitor rate limit lives in memory. CI builds the image and checks these responses on every pull request.

---

## Evaluation on Spider

Both systems are scored on the whole [Spider 1.0](https://yale-lily.github.io/spider) dev set (1,034 questions over 20 databases), by execution, with Spider's official comparison. They use the same model, server and scoring.

| System | Model | Execution accuracy | 95 % CI | Queries that don't run | Run |
|---|---|---|---|---|---|
| Pipeline (CoT → SQL → verify-and-correct) | Qwen2.5-Coder-7B-Instruct, vLLM, float16, temperature 0.1 | 66.4 % (687 / 1,034) | 63.5–69.3 % | 68 (6.6 %) | Dec 2026, [results](results/spider/pipeline-qwen2.5-coder-7b/) |
| [SQL agent](#sql-agent) (tools, up to 10 steps) | same | **72.2 %** (746 / 1,034) | 69.3–74.8 % | 0 | Dec 2026, [results and traces](results/spider/agent-qwen2.5-coder-7b/) |

**What the runs show:**
- **The agent is 5.8 points ahead, and the gap is not chance.** On the same questions it gets 156 right that the pipeline misses, and misses 97 that the pipeline gets right (exact McNemar test, p = 0.0003).
- **Every query the agent submits runs.** `submit_sql` runs the query first, so a reference to a column or table that doesn't exist (68 queries in the pipeline, such as `concert.attendance`) comes back as an error the model can fix.
- **The model decides how much to explore.** On nearly two thirds of questions it described tables, looked up values or ran a draft first. On the rest it wrote the SQL straight away.
- **`car_1`, the pipeline's weakest database, goes from 32 % to 57 %.**
- **It's faster per question:** 1.7 model calls on average, and a median of 24 s against the pipeline's 32 s.
- **What's left is mostly queries that run but return a different result:** 269 of the agent's 288 misses. The other 19 ended without a query that ran.
- **Reference point:** the [OmniSQL paper](https://arxiv.org/abs/2503.02240) reports 73.4 % for the same model with its own prompt. The prompts differ, so this is context, not a like-for-like comparison.

**How it's scored:**
- **Every question counts.** Each gets one status: correct, wrong result, SQL error, timeout, no SQL, generation error or blocked by the input filter. Only "correct" scores.
- **The comparison is Spider's official code** ([test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval), vendored in `benchmarks/vendor/`). Results are compared as bags of rows, with columns in any order. Row order counts only when the gold query has `ORDER BY`.
- **Each predicted query first runs on a read-only connection with a 30-second limit,** because the official code opens the database read-write and can't stop a runaway query.
- **The Spider copy is checked before scoring.** Its `dev.json` must equal the official dev split ([xlangai/spider](https://huggingface.co/datasets/xlangai/spider)), and every gold query must run.

### Reproduce

The evaluation runs on a Kaggle GPU kernel (two T4s):

```bash
kaggle/package_code.sh                                   # the committed code, as dataset <owner>/nl2sql-src
kaggle datasets version -p dist/nl2sql-src -m "code"     # `kaggle datasets create` the first time
kaggle kernels push -p kaggle/spider_eval --accelerator NvidiaTeslaT4
```

`SYSTEMS` in `kaggle/spider_eval/run.py` picks the systems to run. It works with any OpenAI-compatible endpoint too:

```bash
LLM_BASE_URL=http://localhost:8000/v1 LLM_API_KEY=EMPTY MODEL_NAME=Qwen/Qwen2.5-Coder-7B-Instruct \
  python -m benchmarks.run_spider --spider-dir <spider_data> --out <folder> --workers 16 --system agent
```

Outputs:
- `summary.json`: accuracy, interval, counts by status, settings.
- `per_question.csv`: gold and predicted SQL, status and time for every question.
- `traces.jsonl` (agent only): every step of every question.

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
- **SQL Parsing:** sqlparse (pipeline), sqlglot (agent guards)
- **Frontend:** Vanilla HTML/CSS/JavaScript
- **MCP:** the official Python SDK (`mcp`), over stdio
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
├── agent/
│   ├── loop.py             # The agent loop, with tracing
│   ├── tools.py            # Tool definitions and their execution
│   ├── db.py               # Read-only database access and the query guards
│   ├── llm.py              # OpenAI-compatible model client, tool calls in text
│   ├── __main__.py         # python -m agent
│   └── mcp_server.py       # The tools as an MCP server (stdio)
├── demo/
│   ├── web.py              # The agent demo: page, streaming API, limits
│   └── databases/chinook/  # Bundled demo database, its license and examples
├── benchmarks/             # Spider evaluation (see above)
├── kaggle/                 # Kaggle kernels for the evaluation
├── results/                # Committed evaluation results
├── tests/                  # Unit tests
├── utils/
│   └── openai_client.py      # OpenAI SDK client for Z.AI API
├── templates/
│   ├── index.html          # Pipeline page
│   └── agent.html          # Agent demo page
└── public/
    ├── styles.css          # UI styling
    ├── agent.css           # Agent page styling
    └── agent.js            # Agent page: streaming steps and results
```

## Why the Pipeline Page Doesn't Run SQL

The agent page runs queries, but only read-only ones on the bundled demo database. The pipeline page works on any schema you paste, so it is a **query generation** tool rather than an execution engine:

1. **Security** - Executing arbitrary SQL poses significant risks
2. **Flexibility** - Users can review/modify SQL before running on their databases
3. **Database Agnostic** - Works with any SQL dialect without needing connections
4. **Educational Focus** - Transparent reasoning helps users understand SQL
