#!/usr/bin/env bash
#
# DMBD test runner and HTML report generator
# ==========================================
#
# Runs the full unittest suite through run_tests.py and renders an HTML report
# of the results. Works from any directory. Uses the active Python (activate
# DMBD/.venv first; see docs/USAGE.md).
#
# Usage: bash DMBD/run_dmbd_tests.sh [OUTPUT_DIR]
#   OUTPUT_DIR defaults to DMBD/output/test_run (git-ignored).

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${1:-$SCRIPT_DIR/output/test_run}"
PYTHON="${PYTHON:-python3}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

echo "=========================================================="
echo "DMBD test suite"
echo "=========================================================="
echo "Started at: $(date)"
echo "Output directory: $OUTPUT_DIR"
"$PYTHON" -c "import sys, torch; print(f'Python {sys.version.split()[0]}, PyTorch {torch.__version__}')"
command -v ffmpeg >/dev/null 2>&1 || echo "Warning: ffmpeg not found; MP4 animation tests will fail."
echo ""

start_time=$(date +%s)

"$PYTHON" "$SCRIPT_DIR/run_tests.py" --output-dir "$OUTPUT_DIR"
test_status=$?

"$PYTHON" "$SCRIPT_DIR/generate_report.py" --output-dir "$OUTPUT_DIR" || {
  echo "Error: report generation failed" >&2
  exit 1
}

elapsed=$(( $(date +%s) - start_time ))
echo ""
echo "Summary:   $OUTPUT_DIR/test_summary.txt"
echo "Details:   $OUTPUT_DIR/test_results.txt"
echo "Report:    $OUTPUT_DIR/dmbd_report.html"
echo "Elapsed:   ${elapsed}s"

if [ "$test_status" -ne 0 ]; then
  echo "Some tests failed (exit status $test_status)." >&2
fi
exit "$test_status"
