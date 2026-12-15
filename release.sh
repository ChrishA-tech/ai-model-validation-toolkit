#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m coverage run --omit='.venv/*,*/site-packages/*' --include='./api.py,./checks.py,./evidence.py,./risk.py,./sources.py,./validate.py' -m risk "$@"
python -m coverage run --append --omit='.venv/*,*/site-packages/*' --include='./api.py,./checks.py,./evidence.py,./risk.py,./sources.py,./validate.py' -m unittest -v
python -m coverage run --append --omit='.venv/*,*/site-packages/*' --include='./api.py,./checks.py,./evidence.py,./risk.py,./sources.py,./validate.py' -m validate "$@"
python -m coverage report -m --fail-under=80
python temporal.py
mkdir -p dist
tar -czf dist/validation.tar.gz reports data requirements.txt sources.py validate.py test_validation.py README.md release.sh api.py risk.py evidence.py checks.py test_risk.py test_checks.py temporal.py paper.py monitor.py test_temporal.py demo.py LICENSE docs Dockerfile .dockerignore web/public web/app.jsx web/package*.json
tar -tzf dist/validation.tar.gz
(cd dist && sha256sum validation.tar.gz > SHA256SUMS && sha256sum -c SHA256SUMS)
