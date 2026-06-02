#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd "$(dirname "$0")/../.." && pwd)"
plot_dir="$root_dir/artifacts/PlotNeuralNet"
diagram_dir="$root_dir/report/diagrams"

if [ ! -d "$plot_dir" ]; then
    git clone --depth 1 https://github.com/HarisIqbal88/PlotNeuralNet.git "$plot_dir"
fi

python3 "$root_dir/scripts/generate_friend_plotneuralnet_cnn.py"

cd "$diagram_dir"
pdflatex -interaction=nonstopmode -halt-on-error friend_cnn_architecture_plotneuralnet.tex >/tmp/friend-plotneuralnet.log
pdftoppm -png -r 240 -singlefile friend_cnn_architecture_plotneuralnet.pdf ../figures/friend_cnn_architecture
rm -f friend_cnn_architecture_plotneuralnet.aux friend_cnn_architecture_plotneuralnet.log
rm -f friend_cnn_architecture_plotneuralnet.pdf

echo "Built PNG:"
echo "  $root_dir/report/figures/friend_cnn_architecture.png"
