#!/bin/sh
# Rejoue toute la démo dans un conteneur Python 3.13.18 jetable (versions figées dans requirements.txt), puis les tests.
# Sorties dans preuves/ ; une exécution ratée ne remplace pas les preuves existantes. Docker requis.
set -eu
ICI=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$ICI/preuves"
TMP="$ICI/preuves/.demo.tmp"
# MSYS_NO_PATHCONV : sous Git Bash (Windows), empêche la conversion de /code en chemin Windows.
# Téléchargement de l'image à part, pour que son journal n'entre pas dans les preuves.
docker pull -q python:3.13.18-slim > /dev/null
if ! MSYS_NO_PATHCONV=1 docker run --rm -v "$ICI:/code:ro" python:3.13.18-slim sh -c '
  set -e
  pip install -q --root-user-action=ignore --disable-pip-version-check -r /code/requirements.txt
  sh /code/tout.sh
  printf "\n=== tests\n"
  cd /code && python -B -m unittest -v test_regression' > "$TMP" 2>&1; then
  echo "La démo a échoué (Docker lancé ? réseau ?). Sortie partielle : $TMP" >&2
  exit 1
fi
mv "$TMP" "$ICI/preuves/demo.txt"
tail -n 3 "$ICI/preuves/demo.txt"
echo "Preuves : $ICI/preuves/demo.txt"
