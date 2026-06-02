from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
PLOT_NEURAL_NET = ROOT / "artifacts" / "PlotNeuralNet"
OUTPUT = ROOT / "report" / "diagrams" / "cnn_architecture_plotneuralnet.tex"

if not PLOT_NEURAL_NET.exists():
    raise SystemExit(
        "PlotNeuralNet is missing. Run report/diagrams/build_plotneuralnet_cnn.sh "
        "to clone the official repository and generate the diagram."
    )

sys.path.insert(0, str(PLOT_NEURAL_NET))

from pycore.tikzeng import to_begin, to_connection, to_cor, to_end, to_head


def box(
    name,
    caption,
    offset,
    target,
    width,
    height,
    depth,
    fill,
    xlabel="",
    zlabel="",
    opacity=0.82,
):
    return rf"""
\pic[shift={{{offset}}}] at {target}
    {{Box={{
        name={name},
        caption={caption},
        xlabel={{{{{xlabel}, }}}},
        zlabel={zlabel},
        fill={fill},
        opacity={opacity},
        height={height},
        width={width},
        depth={depth}
        }}
    }};
"""


def main():
    arch = [
        to_head("../../artifacts/PlotNeuralNet"),
        "\\usepackage[utf8]{inputenc}\n\\usepackage[T5]{fontenc}\n\\usepackage[vietnamese]{babel}\n",
        "\\usetikzlibrary{calc}\n",
        to_cor(),
        r"""
\def\InputColor{rgb:gray,3;white,7}
\def\FeatureColor{rgb:blue,4;cyan,2;white,5}
\def\PoolMapColor{rgb:green,4;yellow,1;white,5}
\def\VectorColor{rgb:blue,1;white,7}
\def\DenseColor{rgb:red,2;yellow,3;white,5}
\definecolor{LearnableColor}{RGB}{255,244,214}
\definecolor{LearnableBorder}{RGB}{202,128,20}
""",
        to_begin(),
        r"""
\node[font=\Large\bfseries, align=center] at (10.8,6.6,0)
    {Kiến trúc Simple CNN của Sanuxibeat};
\node[font=\small, text=gray, align=center] at (10.8,5.9,0)
    {Motion image được nén thành bốn xác suất cử chỉ};
""",
        box(
            "input",
            "",
            "(0,0,0)",
            "(0,0,0)",
            1,
            32,
            32,
            r"\InputColor",
            "1",
            "32",
        ),
        box(
            "conv",
            "",
            "(3.4,0,0)",
            "(input-east)",
            4,
            32,
            32,
            r"\FeatureColor",
            "8",
            "32",
        ),
        to_connection("input", "conv"),
        box(
            "pool",
            "",
            "(3.0,0,0)",
            "(conv-east)",
            3,
            16,
            16,
            r"\PoolMapColor",
            "8",
            "16",
        ),
        to_connection("conv", "pool"),
        box(
            "flatten",
            "",
            "(3.0,0,0)",
            "(pool-east)",
            2,
            6,
            20,
            r"\VectorColor",
            "2048",
            "",
        ),
        to_connection("pool", "flatten"),
        box(
            "dense",
            "",
            "(2.8,0,0)",
            "(flatten-east)",
            2.5,
            5,
            12,
            r"\DenseColor",
            "4",
            "",
        ),
        to_connection("flatten", "dense"),
        box(
            "softmax",
            "",
            "(2.8,0,0)",
            "(dense-east)",
            2.5,
            5,
            12,
            r"\SoftmaxColor",
            "4",
            "",
        ),
        to_connection("dense", "softmax"),
        r"""
\node[align=center, text width=3.2cm] at ($(input-south)+(-0.7,-3.0,0)$)
    {\textbf{Đầu vào}\\$1 \times 32 \times 32$};
\node[align=center, text width=3.8cm] at ($(conv-south)+(0.9,-3.0,0)$)
    {\textbf{Conv2D $3 \times 3$ + ReLU}\\$8 \times 32 \times 32$};
\node[align=center, text width=3.6cm] at ($(pool-south)+(0,-2.4,0)$)
    {\textbf{MaxPool $2 \times 2$}\\$8 \times 16 \times 16$};
\node[align=center, text width=2.6cm] at ($(flatten-south)+(0,-1.9,0)$)
    {\textbf{Flatten}\\vector 2048};
\node[align=center, text width=2.4cm] at ($(dense-south)+(0,-1.7,0)$)
    {\textbf{Dense}\\4 logits};
\node[align=center, text width=2.8cm] at ($(softmax-south)+(0,-1.7,0)$)
    {\textbf{Softmax}\\xác suất};
\node[align=center, font=\small] at ($(softmax-east)+(2.7,0,0)$)
    {\textbf{Bốn lớp đầu ra}\\idle\\left\\right\\clap};
\draw [connection] (softmax-east) -- node {\midarrow} ($(softmax-east)+(1.2,0,0)$);
\node[rounded corners=2pt, fill=LearnableColor, draw=LearnableBorder,
      inner xsep=5pt, inner ysep=2pt, font=\scriptsize\bfseries]
      at ($(conv-north)+(0,1.0,0)$) {HỌC THAM SỐ};
\node[rounded corners=2pt, fill=LearnableColor, draw=LearnableBorder,
      inner xsep=5pt, inner ysep=2pt, font=\scriptsize\bfseries]
      at ($(dense-north)+(0,1.0,0)$) {HỌC THAM SỐ};
\node[align=center, font=\small] at ($(pool-south)+(6.4,-4.0,0)$)
    {Tham số học được: Conv2D = 80 \quad Dense = 8196 \quad Tổng = 8276};
""",
        to_end(),
    ]
    generated = "".join(arch)
    cleaned = "\n".join(line.rstrip() for line in generated.splitlines()) + "\n"
    OUTPUT.write_text(cleaned, encoding="utf-8")
    print(f"Generated: {OUTPUT}")


if __name__ == "__main__":
    main()
