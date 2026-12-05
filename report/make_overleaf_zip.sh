#!/usr/bin/env bash
# Package the report for Overleaf (New Project -> Upload Project).
# Refreshes figures/ from ../results with every image main.tex includes,
# then zips main.tex, refs.bib and figures/ into overleaf.zip.
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p figures
figs=$(grep -v '^\s*%' main.tex | grep -oE '\\includegraphics(\[[^]]*\])?\{[^}]+\}' | sed -E 's/.*\{([^}]+)\}/\1/' | sort -u)
for f in $figs; do
  cp "../results/$f" figures/
done

rm -f overleaf.zip
zip -X -q overleaf.zip main.tex refs.bib $(printf 'figures/%s ' $figs)
echo "Wrote $(pwd)/overleaf.zip:"
unzip -l overleaf.zip
