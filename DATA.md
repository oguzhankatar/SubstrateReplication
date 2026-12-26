# Data

The raw data are not included. Place the files in the folder `data` of this repository. `python reproduce.py data` checks them.

| Place | Used for | Source | License | How | SHA-256 |
|---|---|---|---|---|---|
| `data/laboratory_A/data.h5` | laboratory A, set 2 | https://doi.org/10.5281/zenodo.14609789 | CC BY 4.0 | download the file data.h5 of the record (355 MB) | `050bf429ae6145f0201b940a25c6b89c5cb1fcdf961adc310fe3a0037f436f05` |
| `data/laboratory_B/nz2c00463_si_004.xlsx` | laboratory B | supporting data of https://doi.org/10.1021/acsenergylett.2c00463 | CC BY-NC 4.0 | download the spreadsheet nz2c00463_si_004.xlsx from the page of the article or from figshare (article 19651133) | `5659033688c14a20d9ce0d26e09b1b87744baca4da2d8a260f7f26f0a1f1e04a` |
| `data/laboratory_A/set1_labels.csv` | laboratory A, set 1 | https://doi.org/10.5281/zenodo.7503391 | CC BY 4.0 | made by: python reproduce.py prepare (tools/read_set1.py reads the labels from the record) | `fd7e957b7e1d9d8970c80c8e2928a93b054f2949906e003f17b9a312c7dd9dd1` |
| `data/laboratory_A/set2_identity.csv.gz` | laboratory A, set 2 | https://doi.org/10.5281/zenodo.14609789 | CC BY 4.0 | made by: python reproduce.py prepare (from data.h5) | `e3786083ea50e3dd173c4f9fca7e7b9620ab2cd512b6def6005ef1c3413d1b46` |
| `data/wafer/thresholds.pkl` | silicon wafer | https://doi.org/10.5281/zenodo.10601293 | CC BY 4.0 | made by: python reproduce.py prepare (reads the table main-fig-3/panel_c.csv from the record) | `dbd2303af1c77c5a523b3d4002027b625f90f42948fe5b55f24723a7f18a9fda` |

Notes

- The rows with "download" are downloaded by hand. The others are made by `python reproduce.py prepare`.
- The checksum of `data.h5` and of the spreadsheet is that of the file. For the csv files it is that of the unpacked text with line feeds as line ends, so it does not depend on the computer. For `thresholds.pkl` it is that of the values written as csv with pandas.
- `data/laboratory_A/set1_labels.csv` holds the labels of the 1,129 cells of set 1. The record has one file of 29.6 GB. `tools/read_set1.py` reads only the labels, through range requests or from a downloaded copy.
- `data/wafer/thresholds.pkl` holds the table `main-fig-3/panel_c.csv` of the record. `tools/read_wafer.py` reads it from the remote zip file through range requests.
- `data/laboratory_A/set2_identity.csv.gz` holds the identifiers and scalar values of `data.h5`.
- The supporting data of laboratory B are in figshare as article number 19651133 and are linked from the page of the article. Their license is CC BY-NC 4.0.
