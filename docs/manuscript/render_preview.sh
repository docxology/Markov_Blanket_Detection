#!/usr/bin/env bash
#
# Render a self-contained HTML preview of the manuscript and, when Chrome or
# Chromium is available, a PDF printed from it. This is a local preview; the
# canonical PDF and HTML come from the docxology/template pipeline (README.md).
#
# Usage: bash docs/manuscript/render_preview.sh [OUTPUT_DIR]
#   OUTPUT_DIR defaults to output/manuscript at the repository root.
# Run DMBD/benchmarks/run_manuscript_analysis.py first so the figures exist.
# Requires pandoc (>= 2.19 for --embed-resources); set CHROME to a browser binary
# to choose one explicitly.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$root/output/manuscript}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"

for fig in fixture_roles static_benchmark lag_benchmark calibration alpha_sweep \
           parameter_recovery sensorimotor_loop; do
  if [ ! -f "$root/output/figures/$fig.png" ]; then
    echo "Missing output/figures/$fig.png; run DMBD/benchmarks/run_manuscript_analysis.py first." >&2
    exit 1
  fi
done

field() { sed -n "s/^ *-\{0,1\} *$1: \"\(.*\)\"$/\1/p" "$here/config.yaml" | head -1; }

cd "$here"
pandoc 0*.md 99_references.md \
  --from markdown --to html5 \
  --citeproc --bibliography references.bib \
  --mathml --standalone --embed-resources \
  --number-sections \
  --css preview.css \
  --metadata title="$(field title)" \
  --metadata subtitle="$(field subtitle)" \
  --metadata author="$(field name)" \
  --metadata date="$(date +%Y-%m-%d)" \
  --metadata lang=en \
  -o "$out/manuscript.html"
echo "HTML: $out/manuscript.html"

chrome="${CHROME:-}"
if [ -z "$chrome" ]; then
  for candidate in google-chrome chromium chromium-browser; do
    if command -v "$candidate" >/dev/null 2>&1; then chrome="$candidate"; break; fi
  done
fi
if [ -n "$chrome" ]; then
  "$chrome" --headless --no-sandbox --disable-gpu --no-pdf-header-footer \
    --print-to-pdf="$out/manuscript.pdf" "file://$out/manuscript.html" 2>/dev/null
  echo "PDF:  $out/manuscript.pdf"
else
  echo "No Chrome/Chromium found; skipped the PDF (set CHROME=/path/to/browser)."
fi
