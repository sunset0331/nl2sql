"""
A tool-using SQL agent: it explores a SQLite database, runs its query read-only, looks at
the result and revises before submitting.

- db.py: read-only database access behind three guards (parser, SQLite authorizer, mode=ro)
- tools.py: list_tables, describe_table, find_values, run_sql, submit_sql
- llm.py: the model interface (any OpenAI-compatible endpoint with tool calling)
- loop.py: the agent loop, with every step traced
- __main__.py: python -m agent --db file.sqlite "question"
- mcp_server.py: the read-only tools as an MCP server, python -m agent.mcp_server --db file.sqlite
"""
