#!/bin/sh
# Render SUMMARY_2PAGE.md to PDF (A4, 2 cm margins, Arial 11 pt) in a temporary folder and print the page count.
# Needs pandoc and Google Chrome. Usage: sh render_summary_pdf.sh [output.pdf]
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
CHROME=${CHROME:-"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cd "$HERE"
pandoc -f markdown-raw_html SUMMARY_2PAGE.md -s --metadata pagetitle=Summary -c summary_print.css --embed-resources -o "$TMP/summary.html"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$TMP/summary.pdf" "file://$TMP/summary.html" 2>/dev/null
PAGES=$(/usr/bin/python3 -c "import re,sys; print(len(re.findall(rb'/Type\\s*/Page[^s]', open(sys.argv[1],'rb').read())))" "$TMP/summary.pdf")
echo "pages: $PAGES"
if [ "${1:-}" != "" ]; then cp "$TMP/summary.pdf" "$1"; fi
[ "$PAGES" -ge 1 ] && [ "$PAGES" -le 2 ]
