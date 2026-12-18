#!/usr/bin/env bash
# Generate summary.tex from ../SUMMARY_2PAGE.md via Pandoc + Lua filter and build summary.pdf via latexmk.
# Usage: bash build_summary_latex.sh [output.pdf]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

MD_SRC="../SUMMARY_2PAGE.md"
TEX_OUT="summary.tex"
PDF_OUT="summary.pdf"
LOG_FILE="summary.log"

if [ ! -f "$MD_SRC" ]; then
  echo "ERROR: source Markdown not found: $MD_SRC" >&2
  exit 1
fi

echo "[1/5] Generating $TEX_OUT from $MD_SRC via pandoc..."
pandoc -f markdown-raw_html \
  --standalone \
  --template=summary_template.tex \
  --lua-filter=summary_filter.lua \
  "$MD_SRC" \
  -o "$TEX_OUT"

echo "[2/5] Compiling $PDF_OUT via latexmk (pdflatex + bibtex)..."
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error "$TEX_OUT"

echo "[3/5] Checking page count and A4 dimensions via pdfinfo..."
PDFINFO_OUT="$(pdfinfo "$PDF_OUT")"
echo "$PDFINFO_OUT" | grep -E '^(Pages|Page size):'
PAGES="$(echo "$PDFINFO_OUT" | awk '/^Pages:/ {print $2}')"
if [ -z "$PAGES" ] || [ "$PAGES" -lt 1 ] || [ "$PAGES" -gt 2 ]; then
  echo "ERROR: expected 1..2 pages, got: $PAGES" >&2
  exit 1
fi

echo "[4/5] Checking $LOG_FILE for Overfull \\hbox warnings > 1.0 pt..."
python3 - "$LOG_FILE" <<'PY'
import re, sys
log = open(sys.argv[1], encoding="utf-8", errors="replace").read()
bad = []
for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)(.*)", log):
    pts = float(m.group(1))
    if pts > 1.0:
        bad.append((pts, m.group(0)))
print(f"overfull_hbox_over_1pt: {len(bad)}")
for pts, line in bad:
    print(f"  FAIL: {line}", file=sys.stderr)
if bad:
    sys.exit(1)
PY

echo "[5/5] Verifying numbers and float references via check_numbers.py..."
python3 check_numbers.py "$MD_SRC" "$TEX_OUT"

if [ "${1:-}" != "" ]; then
  mkdir -p "$(dirname "$1")"
  cp "$PDF_OUT" "$1"
  echo "Copied $PDF_OUT -> $1"
fi

echo "OK: $PDF_OUT built ($PAGES pages, 0 overfull > 1 pt, 0 number differences)."
