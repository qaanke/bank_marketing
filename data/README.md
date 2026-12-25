# Data sources and licensing

| File | Description |
|---|---|
| `bank_original.csv` | Unmodified UCI `bank.csv` sample, semicolon-delimited |
| `bank_modified.xlsx` | Coursework variant of the same 4,521 rows; only the Data worksheet is included, without original workbook metadata |

Source: Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

Official dataset page: https://archive.ics.uci.edu/dataset/222/bank+marketing

The UCI dataset is distributed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The modified version differs only by the following intentionally introduced missing cells; source attribution and the indication of changes are retained here.

| Variable | Introduced missing cells |
|---|---:|
| job | 90 |
| education | 136 |
| balance | 136 |
| campaign | 90 |
| **Total** | **452** |

444 rows contain at least one introduced missing value; all other cell values and original row order match the UCI sample. Literal `unknown` categories are distinct from null values. The target distribution is identical: 521 yes and 4,000 no. 

All reported project results use the modified workbook. The two datasets are not independent samples.

Additional original data documentation: S. Moro, R. Laureano and P. Cortez (2011), *Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology*, ESM 2011, pp. 117–121. http://hdl.handle.net/1822/14838

Data licensing does not automatically license the project code. Publication of the coursework variant and collaborative code should be authorized by the relevant contributors.
