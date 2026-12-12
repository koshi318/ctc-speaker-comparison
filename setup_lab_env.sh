#!/usr/bin/env bash
# Run from any location after downloading/extracting this repository.
# Creates an isolated virtual environment next to the repository folder.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
env_dir="$(dirname "$repo_dir")/.venv"

echo "Repository: $repo_dir"
echo "Virtual environment: $env_dir"
python3 --version
python3 -m venv "$env_dir"

echo
echo "Virtual environment created."
echo "Activate it with:"
printf '  source "%s/bin/activate"\n' "$env_dir"
echo "Then run:"
echo '  python -m pip --version'
echo "Note: this script creates the environment only; it does not install PyTorch."
