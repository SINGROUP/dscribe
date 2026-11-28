#!/usr/bin/env bash
# Can be run from any directory. Extra arguments are passed on.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run ruff format --check "$@"
