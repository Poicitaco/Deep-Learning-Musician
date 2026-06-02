#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

bash diagrams/build_plotneuralnet_cnn.sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

# main.pdf can still be opened independently. Skip its placeholder title page
# only when producing the submission copy with the two-page official cover.
pdfseparate -f 2 main.pdf "$tmp_dir/body-%03d.pdf"
pdfunite cover.pdf "$tmp_dir"/body-*.pdf Sanuxibeat_Midterm_Report.pdf

echo "Built: $(pwd)/Sanuxibeat_Midterm_Report.pdf"
