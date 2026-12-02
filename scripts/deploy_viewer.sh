#!/usr/bin/env bash
# Publish the viewer (viz/) to GitHub Pages: build it and push the built site, with its data, to the gh-pages
# branch of this repository. The data under viz/public/data is not in git; export it first, for example
#   python -m wsp.viz_export mit3 mit8 weightdiff exp06 interventions looping exp05c exp04 exp08
# Pages must be enabled once for the repository (source: branch gh-pages, folder /).
#
# Usage:  scripts/deploy_viewer.sh
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="$(git -C "$REPO" remote get-url origin)"
SOURCE="$(git -C "$REPO" rev-parse --short HEAD)"

test -f "$REPO/viz/public/data/index.json" || { echo "no exported data in viz/public/data: run the exporter first" >&2; exit 1; }
if grep -rIl -e "/Users/" -e "/home/" "$REPO/viz/public/data" --include=manifest.json --include=index.json >/dev/null; then
  echo "a manifest contains a local path; not publishing" >&2
  exit 1
fi

npm run build --prefix "$REPO/viz"

SITE="$(mktemp -d)"
trap 'rm -rf "$SITE"' EXIT
cp -R "$REPO/viz/dist/." "$SITE/"
touch "$SITE/.nojekyll"   # serve the files as they are
git -C "$SITE" init -q -b gh-pages
git -C "$SITE" add -A
git -C "$SITE" -c user.name="$(git -C "$REPO" config user.name)" -c user.email="$(git -C "$REPO" config user.email)" \
  commit -q -m "Viewer built from $SOURCE"
git -C "$SITE" push -q --force "$REMOTE" gh-pages
echo "pushed $(du -sh "$SITE" | cut -f1) to gh-pages (built from $SOURCE)"
