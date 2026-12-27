"""
Spider evaluation for the NL2SQL pipeline.

- run_spider.py: runs a system on every Spider dev question and scores it
- scoring.py: execution accuracy by the official comparison, behind read-only and deadline guards
- core/data_loader.py: Spider's dev set and the schema text the pipeline sees
- vendor/test_suite_sql_eval/: Spider's official execution-match code (Apache-2.0)
"""
