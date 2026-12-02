# Causal Chambers wind tunnel — `wt_validate_v1`

Source: Gamella, Peters, Bühlmann, "Causal chambers as a real-world physical
testbed for AI methodology", *Nature Machine Intelligence* 2025,
doi:10.1038/s42256-024-00964-x (arXiv:2404.11341).

- Dataset: **CC BY 4.0** (downloaded from the Causal Chambers archive).
- Ground truth: adapted from the authors' `causalchamber` package (MIT), function
  `_edges_wt_standard`; copied verbatim into `src/chamber.py` so the score is
  auditable without network access.
- 28 CSV files, 23,449 rows total, 21 manipulable variables, 11 measured sensors,
  42 ground-truth directed edges.
- Each file is a randomised binary intervention on the variable in its filename;
  all other manipulable variables are held constant.

Upstream archive id recorded by the downloader: `bde214eb50abc801307bf7d4aadcafc9`.
Local content hash of the 28 CSVs concatenated in sorted order
(`find . -name '*.csv' | sort | xargs cat | md5sum`): `11a8270a5243f20a98e973e27a4bbffa`.

Reproduce the benchmark with `scripts/run_chamber.py`.
