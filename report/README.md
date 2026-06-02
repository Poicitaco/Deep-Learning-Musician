# Sanuxibeat LaTeX Report

The university-style report uses figures generated from the latest rerun on 511 videos.

Typography follows a common Vietnamese university-project style: Times-compatible
font, 1.5 line spacing, justified paragraphs, and 1.27 cm first-line indentation.

Regenerate experiment figures:

```bash
python scripts/generate_report_figures.py
```

Build from the project root with TeX Live in WSL:

```bash
wsl bash -lc "cd /mnt/c/Users/Poicitaco/Desktop/Musician/report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex"
```

Build the final submission PDF with the official university cover:

```bash
wsl bash -lc "cd /mnt/c/Users/Poicitaco/Desktop/Musician/report && bash build_submission.sh"
```

The submission script keeps `main.pdf` as a standalone report, selects page 2 of
`cover.pdf` (the June 2026 cover), removes the placeholder title page from
`main.pdf`, and writes `Sanuxibeat_Midterm_Report.pdf`. It also regenerates the
CNN architecture diagram with PlotNeuralNet before compiling the report.

Regenerate only the PlotNeuralNet CNN architecture diagram:

```bash
wsl bash -lc "cd /mnt/c/Users/Poicitaco/Desktop/Musician/report && bash diagrams/build_plotneuralnet_cnn.sh"
```

Generate PlantUML flow diagrams with WSL if diagrams change:

```bash
plantuml -tpng -o ../figures diagrams/*.puml
```

See `MANUAL_IMAGES_NEEDED.md` for optional screenshots that require manual capture.
