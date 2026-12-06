#!/bin/sh
# Toutes les démonstrations de la vidéo. Lancé dans un conteneur Python par demo.sh.
set -eu
cd /code
titre() { printf '\n=== %s\n' "$1"; }
titre "Versions"
python --version
python -c "import sklearn, numpy, scipy; print('scikit-learn', sklearn.__version__, '/ numpy', numpy.__version__, '/ scipy', scipy.__version__)"
for f in exercice1 trois_facons freinage appartements anscombe; do
  titre "$f.py"
  python -B "$f.py"
done
