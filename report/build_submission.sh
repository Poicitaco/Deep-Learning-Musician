#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

bash diagrams/build_plotneuralnet_cnn.sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

# cover.pdf contains two templates. Page 2 is the June 2026 submission cover.
pdfseparate -f 2 -l 2 cover.pdf "$tmp_dir/cover-%d.pdf"

# main.pdf can still be opened independently. Skip its placeholder title page
# only when producing the submission copy with the official university cover.
pdfseparate -f 2 main.pdf "$tmp_dir/body-%03d.pdf"
pdfunite "$tmp_dir/cover-2.pdf" "$tmp_dir"/body-*.pdf Sanuxibeat_Midterm_Report.pdf

echo "Built: $(pwd)/Sanuxibeat_Midterm_Report.pdf"
