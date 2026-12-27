"""
A tool-using SQL agent: it explores a SQLite database, runs its query read-only, looks at
the result and revises before submitting.

- db.py: read-only database access behind three guards (parser, SQLite authorizer, mode=ro)
"""
