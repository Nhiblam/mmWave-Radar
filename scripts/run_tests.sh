#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
pytest tests -v --cov=src/fusion --cov=parser --cov=db_store --cov-report=term-missing --cov-report=html:docs/evaluation/coverage-report
