#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "$0")/../.." && pwd)"
plot_dir="$root_dir/artifacts/PlotNeuralNet"
diagram_dir="$root_dir/report/diagrams"

if [ ! -d "$plot_dir" ]; then
    git clone --depth 1 https://github.com/HarisIqbal88/PlotNeuralNet.git "$plot_dir"
fi

python3 "$root_dir/scripts/generate_plotneuralnet_cnn.py"

cd "$diagram_dir"
pdflatex -interaction=nonstopmode -halt-on-error cnn_architecture_plotneuralnet.tex >/tmp/sanuxibeat-plotneuralnet.log
pdftoppm -png -r 220 -singlefile cnn_architecture_plotneuralnet.pdf ../figures/cnn_architecture_plotneuralnet
rm -f cnn_architecture_plotneuralnet.aux cnn_architecture_plotneuralnet.log

echo "Built PlotNeuralNet diagram:"
echo "  $diagram_dir/cnn_architecture_plotneuralnet.pdf"
echo "  $root_dir/report/figures/cnn_architecture_plotneuralnet.png"
