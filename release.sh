#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -W error -m unittest -v
python -W error validate.py "$@"
mkdir -p dist
tar -czf dist/validation.tar.gz reports data requirements.txt sources.py validate.py test_validation.py README.md release.sh
tar -tzf dist/validation.tar.gz
(cd dist && sha256sum validation.tar.gz > SHA256SUMS && sha256sum -c SHA256SUMS)
