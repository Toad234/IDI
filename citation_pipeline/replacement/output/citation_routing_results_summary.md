# Citation-routing results summary

Comparison of **Analysis 1 (raw routing)** vs **Analysis 2 (MeSH-aware / semantically weighted)** from `citation_pipeline/replacement/output/`.

## Headline results

| Metric | Value |
|--------|------:|
| Field corpus papers | 392,290 |
| In-corpus edges | 668,452 |
| Eligible focals (3yr + direct ancestors) | 160,886 |
| With defined raw scores (N_T>0) | 136,698 |
| With N_T≥3 / ≥5 / ≥10 | 103,546 / 84,446 / 59,431 |
| Pooled event share F / B / A | 0.030 / 0.018 / 0.953 |
| Pooled disruption D | 0.012 |
| Mean paper-level P_F (defined) | 0.127 |
| Mean N_T | 23.61 (median 5) |
| % focals with N_B=0 | 79.2% |
| Mean N_A direct → depth1–3 | 22.49 → 115.06 |

## Raw vs MeSH-weighted agreement

| Filter | Top-100 overlap (P_F) | Top-100 overlap (D) | Spearman P_F | Spearman D | n paired |
|--------|----------------------:|--------------------:|-------------:|-----------:|---------:|
| all_defined (N_T≥1) | **61/100** | 61/100 | 0.924 | 0.871 | 132,407 |
| nt_ge_3 (N_T≥3) | **61/100** | 61/100 | 0.907 | 0.855 | 103,090 |
| nt_ge_5 (N_T≥5) | **61/100** | 61/100 | 0.925 | 0.855 | 84,264 |

**Primary top-100 comparison uses N_T≥3** (reduces one-event ties at P_F=1).

- Shared in both top-100 by P_F / P_F^semantic: **61**
- Only in raw top-100: **39**
- Only in MeSH-weighted top-100: **39**
- For reference, with all defined (N_T≥1): **61/100** shared; with N_T≥5: **61/100** shared.

## MeSH validation (linked vs random same-year)

| Measure | Obs mean | Random mean | Cliff's δ |
|---------|----------:|------------:|----------:|
| s_idf_focal | 0.0462 | 0.0065 | 0.466 |
| s_idf_ancestor_max | 0.0913 | 0.0183 | 0.606 |

Linked pairs are substantially more similar than random same-year controls, so MeSH adds discrimination — but raw vs weighted P_F still correlates highly (~0.92–0.94).

## Similarity by routing group

| Group | Mean S_F (IDF) | n | Mean S_A,max | n |
|-------|---------------:|--:|-------------:|--:|
| F | 0.0897 | 106,994 | 0.0906 | 105,096 |
| B | 0.1216 | 64,082 | 0.1520 | 64,458 |
| A | 0.0434 | 3,395,252 | 0.0902 | 3,458,090 |

## Shared top-100 PMIDs (N_T≥3, by raw P_F rank)

| Raw rank | MeSH rank | PMID | Year | N_T | P_F | P_F^sem | D | D^sem |
|---------:|----------:|------|-----:|----:|----:|--------:|--:|------:|
| 1 | 2 | [23747789](https://pubmed.ncbi.nlm.nih.gov/23747789/) | 2013 | 25 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 3 | [21507477](https://pubmed.ncbi.nlm.nih.gov/21507477/) | 2011 | 24 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3 | 7 | [19850229](https://pubmed.ncbi.nlm.nih.gov/19850229/) | 2009 | 15 | 1.000 | 1.000 | 1.000 | 1.000 |
| 4 | 10 | [24113358](https://pubmed.ncbi.nlm.nih.gov/24113358/) | 2013 | 13 | 1.000 | 1.000 | 1.000 | 1.000 |
| 5 | 12 | [30248975](https://pubmed.ncbi.nlm.nih.gov/30248975/) | 2018 | 12 | 1.000 | 1.000 | 1.000 | 1.000 |
| 6 | 13 | [31623894](https://pubmed.ncbi.nlm.nih.gov/31623894/) | 2019 | 12 | 1.000 | 1.000 | 1.000 | 1.000 |
| 7 | 14 | [29247473](https://pubmed.ncbi.nlm.nih.gov/29247473/) | 2018 | 11 | 1.000 | 1.000 | 1.000 | 1.000 |
| 8 | 17 | [12717402](https://pubmed.ncbi.nlm.nih.gov/12717402/) | 2003 | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| 9 | 18 | [28891846](https://pubmed.ncbi.nlm.nih.gov/28891846/) | 2017 | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| 10 | 19 | [28960374](https://pubmed.ncbi.nlm.nih.gov/28960374/) | 2018 | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| 11 | 21 | [29128581](https://pubmed.ncbi.nlm.nih.gov/29128581/) | 2018 | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| 12 | 22 | [34511305](https://pubmed.ncbi.nlm.nih.gov/34511305/) | 2021 | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| 13 | 24 | [36543725](https://pubmed.ncbi.nlm.nih.gov/36543725/) | 2023 | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| 14 | 25 | [20598634](https://pubmed.ncbi.nlm.nih.gov/20598634/) | 2010 | 9 | 1.000 | 1.000 | 1.000 | 1.000 |
| 15 | 26 | [24374070](https://pubmed.ncbi.nlm.nih.gov/24374070/) | 2014 | 9 | 1.000 | 1.000 | 1.000 | 1.000 |
| 16 | 28 | [30995972](https://pubmed.ncbi.nlm.nih.gov/30995972/) | 2019 | 9 | 1.000 | 1.000 | 1.000 | 1.000 |
| 17 | 29 | [32654849](https://pubmed.ncbi.nlm.nih.gov/32654849/) | 2020 | 9 | 1.000 | 1.000 | 1.000 | 1.000 |
| 18 | 30 | [33237602](https://pubmed.ncbi.nlm.nih.gov/33237602/) | 2021 | 9 | 1.000 | 1.000 | 1.000 | 1.000 |
| 19 | 34 | [35286152](https://pubmed.ncbi.nlm.nih.gov/35286152/) | 2022 | 9 | 1.000 | 1.000 | 1.000 | 1.000 |
| 20 | 36 | [25465337](https://pubmed.ncbi.nlm.nih.gov/25465337/) | 2015 | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| 21 | 37 | [25593060](https://pubmed.ncbi.nlm.nih.gov/25593060/) | 2015 | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| 22 | 38 | [26454741](https://pubmed.ncbi.nlm.nih.gov/26454741/) | 2015 | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| 23 | 39 | [28261580](https://pubmed.ncbi.nlm.nih.gov/28261580/) | 2017 | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| 24 | 41 | [30482910](https://pubmed.ncbi.nlm.nih.gov/30482910/) | 2019 | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| 25 | 43 | [31743578](https://pubmed.ncbi.nlm.nih.gov/31743578/) | 2020 | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| 26 | 47 | [33755076](https://pubmed.ncbi.nlm.nih.gov/33755076/) | 2021 | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| 27 | 48 | [34713449](https://pubmed.ncbi.nlm.nih.gov/34713449/) | 2021 | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| 28 | 49 | [35233706](https://pubmed.ncbi.nlm.nih.gov/35233706/) | 2022 | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| 29 | 51 | [18371510](https://pubmed.ncbi.nlm.nih.gov/18371510/) | 2008 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 30 | 53 | [21098818](https://pubmed.ncbi.nlm.nih.gov/21098818/) | 2011 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 31 | 54 | [23584611](https://pubmed.ncbi.nlm.nih.gov/23584611/) | 2013 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 32 | 55 | [25231862](https://pubmed.ncbi.nlm.nih.gov/25231862/) | 2014 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 33 | 56 | [26773418](https://pubmed.ncbi.nlm.nih.gov/26773418/) | 2016 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 34 | 57 | [28544284](https://pubmed.ncbi.nlm.nih.gov/28544284/) | 2017 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 35 | 59 | [29710640](https://pubmed.ncbi.nlm.nih.gov/29710640/) | 2018 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 36 | 60 | [30519008](https://pubmed.ncbi.nlm.nih.gov/30519008/) | 2018 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 37 | 62 | [31475793](https://pubmed.ncbi.nlm.nih.gov/31475793/) | 2019 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 38 | 65 | [32240683](https://pubmed.ncbi.nlm.nih.gov/32240683/) | 2020 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 39 | 66 | [32345566](https://pubmed.ncbi.nlm.nih.gov/32345566/) | 2020 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 40 | 67 | [32574570](https://pubmed.ncbi.nlm.nih.gov/32574570/) | 2020 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 41 | 69 | [33401373](https://pubmed.ncbi.nlm.nih.gov/33401373/) | 2021 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 42 | 70 | [33670136](https://pubmed.ncbi.nlm.nih.gov/33670136/) | 2021 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 44 | 76 | [36623438](https://pubmed.ncbi.nlm.nih.gov/36623438/) | 2023 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 45 | 77 | [37048478](https://pubmed.ncbi.nlm.nih.gov/37048478/) | 2023 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 46 | 78 | [37105208](https://pubmed.ncbi.nlm.nih.gov/37105208/) | 2023 | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| 47 | 79 | [12894008](https://pubmed.ncbi.nlm.nih.gov/12894008/) | 2003 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 48 | 81 | [17383422](https://pubmed.ncbi.nlm.nih.gov/17383422/) | 2007 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 49 | 82 | [18399711](https://pubmed.ncbi.nlm.nih.gov/18399711/) | 2008 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 50 | 85 | [21850056](https://pubmed.ncbi.nlm.nih.gov/21850056/) | 2012 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 51 | 86 | [21867833](https://pubmed.ncbi.nlm.nih.gov/21867833/) | 2011 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 52 | 88 | [23083779](https://pubmed.ncbi.nlm.nih.gov/23083779/) | 2012 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 53 | 89 | [23856358](https://pubmed.ncbi.nlm.nih.gov/23856358/) | 2013 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 54 | 90 | [25061536](https://pubmed.ncbi.nlm.nih.gov/25061536/) | 2014 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 55 | 91 | [25521402](https://pubmed.ncbi.nlm.nih.gov/25521402/) | 2014 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 56 | 92 | [26088592](https://pubmed.ncbi.nlm.nih.gov/26088592/) | 2016 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 57 | 93 | [26862927](https://pubmed.ncbi.nlm.nih.gov/26862927/) | 2016 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 58 | 94 | [28034901](https://pubmed.ncbi.nlm.nih.gov/28034901/) | 2017 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 59 | 95 | [28124434](https://pubmed.ncbi.nlm.nih.gov/28124434/) | 2017 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 60 | 97 | [28437620](https://pubmed.ncbi.nlm.nih.gov/28437620/) | 2017 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 61 | 99 | [28556024](https://pubmed.ncbi.nlm.nih.gov/28556024/) | 2017 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| 62 | 100 | [28671042](https://pubmed.ncbi.nlm.nih.gov/28671042/) | 2017 | 6 | 1.000 | 1.000 | 1.000 | 1.000 |

## Only in raw top-100 (N_T≥3)

| Raw rank | PMID | Year | N_T | P_F | P_F^sem |
|---------:|------|-----:|----:|----:|--------:|
| 43 | [34173453](https://pubmed.ncbi.nlm.nih.gov/34173453/) | 2020 | 7 | 1.000 | NA |
| 63 | [28889110](https://pubmed.ncbi.nlm.nih.gov/28889110/) | 2017 | 6 | 1.000 | 1.000 |
| 64 | [29117335](https://pubmed.ncbi.nlm.nih.gov/29117335/) | 2017 | 6 | 1.000 | 1.000 |
| 65 | [29164038](https://pubmed.ncbi.nlm.nih.gov/29164038/) | 2017 | 6 | 1.000 | 1.000 |
| 66 | [29285689](https://pubmed.ncbi.nlm.nih.gov/29285689/) | 2018 | 6 | 1.000 | 1.000 |
| 67 | [29954871](https://pubmed.ncbi.nlm.nih.gov/29954871/) | 2019 | 6 | 1.000 | 1.000 |
| 68 | [30096087](https://pubmed.ncbi.nlm.nih.gov/30096087/) | 2018 | 6 | 1.000 | 1.000 |
| 69 | [31493613](https://pubmed.ncbi.nlm.nih.gov/31493613/) | 2019 | 6 | 1.000 | 1.000 |
| 70 | [32004121](https://pubmed.ncbi.nlm.nih.gov/32004121/) | 2020 | 6 | 1.000 | 1.000 |
| 71 | [33443539](https://pubmed.ncbi.nlm.nih.gov/33443539/) | 2021 | 6 | 1.000 | 1.000 |
| 72 | [33502455](https://pubmed.ncbi.nlm.nih.gov/33502455/) | 2021 | 6 | 1.000 | 1.000 |
| 73 | [34094955](https://pubmed.ncbi.nlm.nih.gov/34094955/) | 2021 | 6 | 1.000 | 1.000 |
| 74 | [34313331](https://pubmed.ncbi.nlm.nih.gov/34313331/) | 2021 | 6 | 1.000 | 1.000 |
| 75 | [35078900](https://pubmed.ncbi.nlm.nih.gov/35078900/) | 2022 | 6 | 1.000 | 1.000 |
| 76 | [35432985](https://pubmed.ncbi.nlm.nih.gov/35432985/) | 2022 | 6 | 1.000 | 1.000 |
| 77 | [35857304](https://pubmed.ncbi.nlm.nih.gov/35857304/) | 2022 | 6 | 1.000 | 1.000 |
| 78 | [35881121](https://pubmed.ncbi.nlm.nih.gov/35881121/) | 2022 | 6 | 1.000 | 1.000 |
| 79 | [36582703](https://pubmed.ncbi.nlm.nih.gov/36582703/) | 2022 | 6 | 1.000 | 1.000 |
| 80 | [11975927](https://pubmed.ncbi.nlm.nih.gov/11975927/) | 2002 | 5 | 1.000 | 1.000 |
| 81 | [15647576](https://pubmed.ncbi.nlm.nih.gov/15647576/) | 2005 | 5 | 1.000 | 1.000 |
| 82 | [16012489](https://pubmed.ncbi.nlm.nih.gov/16012489/) | 2005 | 5 | 1.000 | 1.000 |
| 83 | [16547617](https://pubmed.ncbi.nlm.nih.gov/16547617/) | 2006 | 5 | 1.000 | 1.000 |
| 84 | [16705565](https://pubmed.ncbi.nlm.nih.gov/16705565/) | 2006 | 5 | 1.000 | 1.000 |
| 85 | [17320377](https://pubmed.ncbi.nlm.nih.gov/17320377/) | 2007 | 5 | 1.000 | 1.000 |
| 86 | [17891282](https://pubmed.ncbi.nlm.nih.gov/17891282/) | 2007 | 5 | 1.000 | 1.000 |
| 87 | [17985352](https://pubmed.ncbi.nlm.nih.gov/17985352/) | 2007 | 5 | 1.000 | 1.000 |
| 88 | [19063642](https://pubmed.ncbi.nlm.nih.gov/19063642/) | 2009 | 5 | 1.000 | 1.000 |
| 89 | [19193909](https://pubmed.ncbi.nlm.nih.gov/19193909/) | 2009 | 5 | 1.000 | 1.000 |
| 90 | [19933242](https://pubmed.ncbi.nlm.nih.gov/19933242/) | 2010 | 5 | 1.000 | 1.000 |
| 91 | [20040041](https://pubmed.ncbi.nlm.nih.gov/20040041/) | 2010 | 5 | 1.000 | 1.000 |
| 92 | [20103246](https://pubmed.ncbi.nlm.nih.gov/20103246/) | 2010 | 5 | 1.000 | 1.000 |
| 93 | [20801780](https://pubmed.ncbi.nlm.nih.gov/20801780/) | 2010 | 5 | 1.000 | 1.000 |
| 94 | [21119612](https://pubmed.ncbi.nlm.nih.gov/21119612/) | 2011 | 5 | 1.000 | 1.000 |
| 95 | [21643021](https://pubmed.ncbi.nlm.nih.gov/21643021/) | 2012 | 5 | 1.000 | 1.000 |
| 96 | [21870096](https://pubmed.ncbi.nlm.nih.gov/21870096/) | 2011 | 5 | 1.000 | 1.000 |
| 97 | [21949218](https://pubmed.ncbi.nlm.nih.gov/21949218/) | 2011 | 5 | 1.000 | 1.000 |
| 98 | [22661458](https://pubmed.ncbi.nlm.nih.gov/22661458/) | 2013 | 5 | 1.000 | 1.000 |
| 99 | [22926176](https://pubmed.ncbi.nlm.nih.gov/22926176/) | 2012 | 5 | 1.000 | 1.000 |
| 100 | [23222414](https://pubmed.ncbi.nlm.nih.gov/23222414/) | 2013 | 5 | 1.000 | 1.000 |

## Only in MeSH-weighted top-100 (N_T≥3)

| MeSH rank | PMID | Year | N_T | P_F^sem | P_F raw |
|----------:|------|-----:|----:|--------:|--------:|
| 1 | [32288597](https://pubmed.ncbi.nlm.nih.gov/32288597/) | 2020 | 40 | 1.000 | 0.975 |
| 4 | [35330751](https://pubmed.ncbi.nlm.nih.gov/35330751/) | 2022 | 18 | 1.000 | 0.056 |
| 5 | [30677901](https://pubmed.ncbi.nlm.nih.gov/30677901/) | 2019 | 17 | 1.000 | 0.941 |
| 6 | [33101038](https://pubmed.ncbi.nlm.nih.gov/33101038/) | 2020 | 17 | 1.000 | 0.059 |
| 8 | [29088705](https://pubmed.ncbi.nlm.nih.gov/29088705/) | 2017 | 15 | 1.000 | 0.933 |
| 9 | [34360768](https://pubmed.ncbi.nlm.nih.gov/34360768/) | 2021 | 14 | 1.000 | 0.929 |
| 11 | [31928404](https://pubmed.ncbi.nlm.nih.gov/31928404/) | 2020 | 13 | 1.000 | 0.923 |
| 15 | [33406279](https://pubmed.ncbi.nlm.nih.gov/33406279/) | 2021 | 11 | 1.000 | 0.909 |
| 16 | [36720561](https://pubmed.ncbi.nlm.nih.gov/36720561/) | 2023 | 11 | 1.000 | 0.091 |
| 20 | [29072975](https://pubmed.ncbi.nlm.nih.gov/29072975/) | 2018 | 10 | 1.000 | 0.700 |
| 23 | [35655306](https://pubmed.ncbi.nlm.nih.gov/35655306/) | 2022 | 10 | 1.000 | 0.600 |
| 27 | [24844904](https://pubmed.ncbi.nlm.nih.gov/24844904/) | 2012 | 9 | 1.000 | 0.889 |
| 31 | [33737510](https://pubmed.ncbi.nlm.nih.gov/33737510/) | 2021 | 9 | 1.000 | 0.778 |
| 32 | [35038861](https://pubmed.ncbi.nlm.nih.gov/35038861/) | 2022 | 9 | 1.000 | 0.889 |
| 33 | [35108265](https://pubmed.ncbi.nlm.nih.gov/35108265/) | 2022 | 9 | 1.000 | 0.889 |
| 35 | [21358368](https://pubmed.ncbi.nlm.nih.gov/21358368/) | 2011 | 8 | 1.000 | 0.875 |
| 40 | [29554751](https://pubmed.ncbi.nlm.nih.gov/29554751/) | 2018 | 8 | 1.000 | 0.375 |
| 42 | [31560376](https://pubmed.ncbi.nlm.nih.gov/31560376/) | 2020 | 8 | 1.000 | 0.875 |
| 44 | [31928354](https://pubmed.ncbi.nlm.nih.gov/31928354/) | 2020 | 8 | 1.000 | 0.875 |
| 45 | [32834799](https://pubmed.ncbi.nlm.nih.gov/32834799/) | 2020 | 8 | 1.000 | 0.625 |
| 46 | [32946836](https://pubmed.ncbi.nlm.nih.gov/32946836/) | 2021 | 8 | 1.000 | 0.750 |
| 50 | [38505730](https://pubmed.ncbi.nlm.nih.gov/38505730/) | 2023 | 8 | 1.000 | 0.500 |
| 52 | [19155908](https://pubmed.ncbi.nlm.nih.gov/19155908/) | 2009 | 7 | 1.000 | 0.714 |
| 58 | [29290568](https://pubmed.ncbi.nlm.nih.gov/29290568/) | 2018 | 7 | 1.000 | 0.429 |
| 61 | [30903886](https://pubmed.ncbi.nlm.nih.gov/30903886/) | 2019 | 7 | 1.000 | 0.857 |
| 63 | [31555512](https://pubmed.ncbi.nlm.nih.gov/31555512/) | 2019 | 7 | 1.000 | 0.857 |
| 64 | [31798382](https://pubmed.ncbi.nlm.nih.gov/31798382/) | 2019 | 7 | 1.000 | 0.571 |
| 68 | [32983653](https://pubmed.ncbi.nlm.nih.gov/32983653/) | 2019 | 7 | 1.000 | 0.286 |
| 71 | [34305603](https://pubmed.ncbi.nlm.nih.gov/34305603/) | 2021 | 7 | 1.000 | 0.857 |
| 72 | [34340104](https://pubmed.ncbi.nlm.nih.gov/34340104/) | 2021 | 7 | 1.000 | 0.857 |
| 73 | [34900524](https://pubmed.ncbi.nlm.nih.gov/34900524/) | 2021 | 7 | 1.000 | 0.714 |
| 74 | [35903086](https://pubmed.ncbi.nlm.nih.gov/35903086/) | 2022 | 7 | 1.000 | 0.143 |
| 75 | [36622168](https://pubmed.ncbi.nlm.nih.gov/36622168/) | 2023 | 7 | 1.000 | 0.286 |
| 80 | [15534397](https://pubmed.ncbi.nlm.nih.gov/15534397/) | 2004 | 6 | 1.000 | 0.167 |
| 83 | [21357952](https://pubmed.ncbi.nlm.nih.gov/21357952/) | 2011 | 6 | 1.000 | 0.833 |
| 84 | [21831279](https://pubmed.ncbi.nlm.nih.gov/21831279/) | 2011 | 6 | 1.000 | 0.667 |
| 87 | [22884100](https://pubmed.ncbi.nlm.nih.gov/22884100/) | 2012 | 6 | 1.000 | 0.833 |
| 96 | [28125384](https://pubmed.ncbi.nlm.nih.gov/28125384/) | 2017 | 6 | 1.000 | 0.833 |
| 98 | [28441255](https://pubmed.ncbi.nlm.nih.gov/28441255/) | 2017 | 6 | 1.000 | 0.833 |

## Interpretation

Under the primary filter (N_T≥3), **61 of the top 100** papers by raw focal-only routing share the MeSH-weighted top 100. Overall score agreement is high (Spearman P_F≈0.91), so semantic weighting rarely overturns the broad ranking, but it does reshuffle the extreme tail (39 unique to each list).

Sparse N_T remains the main caveat for paper-level top lists; prefer N_T≥3 or ≥5 when naming “top” papers.

## Source files

- `citation_routing_paper_level.csv`
- `mesh_aware_citation_routing_paper_level.csv`
- `citation_routing_coverage.csv` / `citation_routing_distributions.csv`
- `mesh_routing_validation.csv` / `mesh_routing_group_comparison.csv`
- Full reports: `citation_routing_analysis.md`, `mesh_aware_citation_routing_analysis.md`
