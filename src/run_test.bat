@echo off
set PYTHONPATH=src
python -m pytest tests -v --cov=src/fusion --cov=parser --cov=db_store --cov-report=term-missing --cov-report=html:docs/evaluation/coverage-report
