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

Generate PlantUML flow diagrams with WSL if diagrams change:

```bash
plantuml -tpng -o ../figures diagrams/*.puml
```

See `MANUAL_IMAGES_NEEDED.md` for optional screenshots that require manual capture.
