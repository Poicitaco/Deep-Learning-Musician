from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
PLOT_NEURAL_NET = ROOT / "artifacts" / "PlotNeuralNet"
OUTPUT = ROOT / "report" / "diagrams" / "friend_cnn_architecture_plotneuralnet.tex"

if not PLOT_NEURAL_NET.exists():
    raise SystemExit(
        "PlotNeuralNet is missing. Run report/diagrams/build_friend_plotneuralnet_cnn.sh "
        "to clone the official repository and generate the diagram."
    )

sys.path.insert(0, str(PLOT_NEURAL_NET))

from pycore.tikzeng import to_begin, to_cor, to_end, to_head


def box(name, offset, target, width, height, depth, fill, opacity=0.86):
    return rf"""
\pic[shift={{{offset}}}] at {target}
    {{Box={{
        name={name},
        fill={fill},
        opacity={opacity},
        height={height},
        width={width},
        depth={depth}
        }}
    }};
"""


def arrow(source, target, label=""):
    return rf"""
\draw [connection] ({source}-east) -- node {{\midarrow}}
    node[midway, above=7pt, sloped=false, font=\small\bfseries] {{{label}}}
    ({target}-west);
"""


def label(name, title, shape, shift):
    return rf"""
\node[align=center, text width=3.7cm] at ($({name}-south)+{shift}$)
    {{\textbf{{{title}}}\\{shape}}};
"""


def learnable(name):
    return rf"""
\node[rounded corners=2pt, fill=LearnableColor, draw=LearnableBorder,
      inner xsep=5pt, inner ysep=2pt, font=\scriptsize\bfseries]
      at ($({name}-north)+(0,1.0,0)$) {{HỌC THAM SỐ}};
"""


def main():
    arch = [
        to_head("../../artifacts/PlotNeuralNet"),
        "\\usepackage[utf8]{inputenc}\n\\usepackage[T5]{fontenc}\n\\usepackage[vietnamese]{babel}\n",
        "\\usetikzlibrary{calc}\n",
        to_cor(),
        r"""
\def\InputColor{rgb:gray,2;white,8}
\def\ConvOneColor{rgb:blue,4;cyan,3;white,5}
\def\ConvTwoColor{rgb:blue,5;violet,2;white,5}
\def\PoolMapColor{rgb:green,4;yellow,2;white,6}
\def\VectorColor{rgb:violet,2;white,8}
\def\DenseColor{rgb:red,2;yellow,4;white,6}
\def\OutputColor{rgb:red,4;yellow,1;white,5}
\definecolor{LearnableColor}{RGB}{255,244,214}
\definecolor{LearnableBorder}{RGB}{202,128,20}
""",
        to_begin(),
        r"""
\node[font=\Large\bfseries, align=center] at (13.0,7.2,0)
    {Kiến trúc CNN phân loại nhị phân};
\node[font=\small, text=gray, align=center] at (13.0,6.4,0)
    {Hai khối trích xuất đặc trưng và hai lớp Dense học tham số};
""",
        box("input", "(0,0,0)", "(0,0,0)", 1, 30, 30, r"\InputColor"),
        box("conv1", "(2.4,0,0)", "(input-east)", 4, 30, 30, r"\ConvOneColor"),
        arrow("input", "conv1"),
        box("pool1", "(2.3,0,0)", "(conv1-east)", 3, 17, 17, r"\PoolMapColor"),
        arrow("conv1", "pool1", "ReLU"),
        box("conv2", "(2.6,0,0)", "(pool1-east)", 5, 17, 17, r"\ConvTwoColor"),
        arrow("pool1", "conv2"),
        box("pool2", "(2.3,0,0)", "(conv2-east)", 4, 10, 10, r"\PoolMapColor"),
        arrow("conv2", "pool2", "ReLU"),
        box("flatten", "(2.5,0,0)", "(pool2-east)", 2, 5, 17, r"\VectorColor"),
        arrow("pool2", "flatten"),
        box("dense1", "(2.4,0,0)", "(flatten-east)", 2.5, 5, 11, r"\DenseColor"),
        arrow("flatten", "dense1"),
        box("dense2", "(2.5,0,0)", "(dense1-east)", 2.5, 4, 8, r"\OutputColor"),
        arrow("dense1", "dense2", "ReLU"),
        r"""
\draw [connection] (dense2-east) -- node {\midarrow} ($(dense2-east)+(1.7,0,0)$);
\node[align=center, font=\small] at ($(dense2-east)+(2.9,0,0)$)
    {\textbf{Đầu ra}\\1 logit};
""",
        label("input", "Input", r"$1 \times 48 \times 48$", "(0,-3.1,0)"),
        label("conv1", r"Conv2D $3 \times 3$", r"$8 \times 48 \times 48$", "(0,-3.1,0)"),
        label("pool1", r"MaxPool $2 \times 2$", r"$8 \times 24 \times 24$", "(0,-2.5,0)"),
        label("conv2", r"Conv2D $3 \times 3$", r"$16 \times 24 \times 24$", "(0,-2.5,0)"),
        label("pool2", r"MaxPool $2 \times 2$", r"$16 \times 12 \times 12$", "(0,-2.2,0)"),
        label("flatten", "Flatten", r"$2304$", "(0,-1.8,0)"),
        label("dense1", "Dense", r"$2304 \rightarrow 32$", "(0,-1.7,0)"),
        label("dense2", "Dense", r"$32 \rightarrow 1$", "(0,-1.6,0)"),
        learnable("conv1"),
        learnable("conv2"),
        learnable("dense1"),
        learnable("dense2"),
        r"""
\node[align=center, font=\small, text=gray] at ($(pool2-south)+(3.2,-4.0,0)$)
    {Giả định: Conv2D dùng padding = 1; sau mỗi khối convolution là ReLU và MaxPool $2 \times 2$.};
""",
        to_end(),
    ]
    generated = "".join(arch)
    cleaned = "\n".join(line.rstrip() for line in generated.splitlines()) + "\n"
    OUTPUT.write_text(cleaned, encoding="utf-8")
    print(f"Generated: {OUTPUT}")


if __name__ == "__main__":
    main()
