# Final report for the COMSYS Hackathon-8 organisers

Deliverables requested by the organisers (report + paper), in `out/`:

| File | What |
|---|---|
| `out/MedBhasha_JUSL_Health_Home_Final_Report.pdf` | the report (team, institution, members, methodology, techniques, architecture, innovations, metrics, example answers) |
| `out/MedBhasha_JUSL_Health_Home_architecture.png` | architecture diagram, 5400 × 4050 px |
| `out/MedBhasha_JUSL_Health_Home_architecture.svg` | same diagram, vector, with subsetted Noto fonts embedded so Bengali renders anywhere |
| `out/figures/*.svg` | the report's 12 charts as individual vector files |

The PDF ends with Appendix A, "Proof of work": cells from the executed demo notebook with their saved outputs, the 16 finale slides, and the reproducibility, test and validator logs. Their sources are in `sources/` (notebook, slide deck, logs). Rendering the slides needs LibreOffice (`soffice`) and `pdftoppm`.

Rebuild (needs Python deps from `requirements.txt`, `fonttools`, Node Playwright with Chromium, and the Noto Sans / Noto Serif / Noto Sans Bengali / Noto Serif Bengali fonts):

```bash
python final_report/build_report.py
```

Every number is read from the hash-verified files in `outputs/`; charts are drawn as SVG and rendered by Chromium so that Bengali text is shaped correctly.
