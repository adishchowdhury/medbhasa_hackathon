# Final report for the COMSYS Hackathon-8 organisers

Deliverables requested by the organisers (report + paper), in `out/`:

| File | What |
|---|---|
| `out/MedBhasha_JUSL_Health_Home_Final_Report.pdf` | the report (team, institution, members, methodology, techniques, architecture, innovations, metrics, example answers) |
| `out/MedBhasha_JUSL_Health_Home_architecture.png` | architecture diagram, 5400 × 4050 px |
| `out/MedBhasha_JUSL_Health_Home_architecture.svg` | same diagram, vector, with subsetted Noto fonts embedded so Bengali renders anywhere |
| `out/figures/*.svg` | the report's 12 charts as individual vector files |

The PDF ends with Appendix A, "Verification logs": the reproducibility re-run, the sanity tests, the official validator reports and the run manifest. The logs are in `sources/`.

Rebuild (needs Python deps from `requirements.txt`, `fonttools`, Node Playwright with Chromium, and the Noto Sans / Noto Serif / Noto Sans Bengali / Noto Serif Bengali fonts):

```bash
python final_report/build_report.py
```

Every number is read from the hash-verified files in `outputs/`; charts are drawn as SVG and rendered by Chromium so that Bengali text is shaped correctly.
