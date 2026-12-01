#!/usr/bin/env python3
"""
Query seed PMID(s) and plot where they are cited over time (annual choropleth).

Academic use:
  For each seed paper, show (1) origin country and (2) a year-animated world
  heatmap of citing-paper countries. Empty countries are excluded. Counts are
  citing papers in the local corpus that list the seed among their references.

Requires: data/citation_geo.sqlite from build_citation_geo.py
  python build_citation_geo.py

Usage:
  python plot_citation_heatmap.py 10579807
  python plot_citation_heatmap.py 10579807 10602244 --out-dir figures
  python plot_citation_heatmap.py --pmids-file seeds.txt
  python plot_citation_heatmap.py 10579807 --cumulative
"""

from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(SCRIPT_DIR, "data", "citation_geo.sqlite")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "figures")

# Plotly choropleth expects ISO-3 or standard English names; our affiliation
# strings are mostly Plotly-compatible. A few common aliases are normalized.
COUNTRY_ALIAS = {
    "United States of America": "United States",
    "USA": "United States",
    "US": "United States",
    "UK": "United Kingdom",
    "Britain": "United Kingdom",
    "South Korea": "Korea, South",
    "Republic of Korea": "Korea, South",
    "Korea": "Korea, South",
    "North Korea": "Korea, North",
    "Russia": "Russian Federation",
    "Czech Republic": "Czechia",
    "Ivory Coast": "Cote d'Ivoire",
    "Côte d'Ivoire": "Cote d'Ivoire",
    "Vietnam": "Viet Nam",
    "Iran": "Iran, Islamic Republic of",
    "Syria": "Syrian Arab Republic",
    "Tanzania": "Tanzania, United Republic of",
    "Venezuela": "Venezuela, Bolivarian Republic of",
    "Bolivia": "Bolivia, Plurinational State of",
    "Taiwan": "Taiwan, Province of China",
    "Hong Kong": "Hong Kong",
    "Macau": "Macao",
    "Palestine": "Palestine, State of",
    "Brunei": "Brunei Darussalam",
}


def parse_pmids(args: argparse.Namespace) -> List[str]:
    pmids: List[str] = []
    if args.pmids_file:
        with open(args.pmids_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                pmids.extend(tok.strip() for tok in line.replace(",", " ").split())
    pmids.extend(str(p).strip() for p in (args.pmids or []))
    # unique, preserve order
    seen = set()
    out = []
    for p in pmids:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    if not out:
        raise SystemExit("Provide at least one PMID (positional or --pmids-file).")
    return out


def fetch_seed_meta(
    conn: sqlite3.Connection, pmids: Sequence[str]
) -> Dict[str, Tuple[Optional[int], Optional[str]]]:
    cur = conn.cursor()
    out: Dict[str, Tuple[Optional[int], Optional[str]]] = {
        p: (None, None) for p in pmids
    }
    qmarks = ",".join("?" * len(pmids))
    cur.execute(
        f"SELECT pmid, year, country FROM pmid_meta WHERE pmid IN ({qmarks})",
        list(pmids),
    )
    for pmid, year, country in cur.fetchall():
        out[pmid] = (year, country)
    return out


def fetch_citations(
    conn: sqlite3.Connection, pmids: Sequence[str]
) -> pd.DataFrame:
    """Long table of incoming citations with citing country/year."""
    qmarks = ",".join("?" * len(pmids))
    df = pd.read_sql_query(
        f"""
        SELECT
            cited_pmid AS seed_pmid,
            citing_pmid,
            citing_year,
            citing_country
        FROM cited_by
        WHERE cited_pmid IN ({qmarks})
          AND citing_country IS NOT NULL
          AND TRIM(citing_country) != ''
        """,
        conn,
        params=list(pmids),
    )
    if not df.empty:
        df["citing_country"] = df["citing_country"].map(
            lambda c: COUNTRY_ALIAS.get(c, c)
        )
        # Drop empties again after alias (shouldn't happen)
        df = df[df["citing_country"].astype(str).str.strip() != ""]
    return df


def write_trace_csv(
    path: str,
    seed_meta: Dict[str, Tuple[Optional[int], Optional[str]]],
    cites: pd.DataFrame,
) -> None:
    """Merged analysis CSV for the queried seeds (one row per citing paper)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "seed_pmid",
                "seed_country",
                "seed_year",
                "citing_pmid",
                "citing_country",
                "citing_year",
            ]
        )
        if cites.empty:
            return
        for row in cites.itertuples(index=False):
            sy, sc = seed_meta.get(row.seed_pmid, (None, None))
            # Exclude empty citing country (already filtered); skip empty seed country in meta only.
            w.writerow(
                [
                    row.seed_pmid,
                    sc or "",
                    "" if sy is None else sy,
                    row.citing_pmid,
                    row.citing_country,
                    "" if pd.isna(row.citing_year) else int(row.citing_year),
                ]
            )


def aggregate_year_country(
    cites: pd.DataFrame, cumulative: bool
) -> pd.DataFrame:
    """Return columns: seed_pmid, year, country, n_citations."""
    if cites.empty:
        return pd.DataFrame(columns=["seed_pmid", "year", "country", "n_citations"])

    d = cites.dropna(subset=["citing_year"]).copy()
    d["citing_year"] = d["citing_year"].astype(int)
    d = d[d["citing_country"].astype(str).str.strip() != ""]

    yearly = (
        d.groupby(["seed_pmid", "citing_year", "citing_country"], as_index=False)
        .size()
        .rename(
            columns={
                "citing_year": "year",
                "citing_country": "country",
                "size": "n_citations",
            }
        )
    )

    if not cumulative:
        return yearly

    # Cumulative from first citation year through each year.
    rows = []
    for seed, g in yearly.groupby("seed_pmid"):
        years = sorted(g["year"].unique())
        running: Dict[str, int] = defaultdict(int)
        for y in years:
            for _, r in g[g["year"] == y].iterrows():
                running[r["country"]] += int(r["n_citations"])
            for country, n in running.items():
                rows.append(
                    {
                        "seed_pmid": seed,
                        "year": y,
                        "country": country,
                        "n_citations": n,
                    }
                )
    return pd.DataFrame(rows)


def plot_seed(
    seed: str,
    seed_year: Optional[int],
    seed_country: Optional[str],
    agg: pd.DataFrame,
    out_html: str,
    cumulative: bool,
) -> None:
    try:
        import plotly.express as px
    except ImportError as e:
        raise SystemExit(
            "plotly is required. Use heatmap-lines/.venv:\n"
            "  .venv/bin/pip install plotly pandas"
        ) from e

    title_bits = [f"PMID {seed}"]
    if seed_country:
        title_bits.append(f"origin: {seed_country}")
    if seed_year is not None:
        title_bits.append(f"published {seed_year}")
    mode = "cumulative citations" if cumulative else "citations that year"
    title = " — ".join(title_bits) + f"<br><sup>Geographic uptake ({mode})</sup>"

    if agg.empty:
        # Minimal empty figure with explanation.
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.update_layout(
            title=title + "<br><sup>No in-corpus citing papers with country.</sup>",
            template="plotly_white",
        )
        fig.write_html(out_html, include_plotlyjs="cdn")
        return

    # Shared colorscale across years for readable animation.
    zmax = max(int(agg["n_citations"].max()), 1)
    fig = px.choropleth(
        agg,
        locations="country",
        locationmode="country names",
        color="n_citations",
        hover_name="country",
        animation_frame="year",
        color_continuous_scale="YlOrRd",
        range_color=(0, zmax),
        title=title,
        labels={"n_citations": "Citing papers"},
    )
    fig.update_geos(
        showcountries=True,
        showcoastlines=True,
        showland=True,
        landcolor="rgb(245,245,245)",
        projection_type="natural earth",
    )
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=10, r=10, t=80, b=10),
        coloraxis_colorbar=dict(title="N"),
    )
    fig.write_html(out_html, include_plotlyjs="cdn")


def plot_combined(
    agg: pd.DataFrame,
    seed_meta: Dict[str, Tuple[Optional[int], Optional[str]]],
    out_html: str,
    cumulative: bool,
) -> None:
    """One map pooling all seeds (list mode)."""
    try:
        import plotly.express as px
    except ImportError as e:
        raise SystemExit("plotly required") from e

    if agg.empty:
        raise SystemExit("No citations to plot for the given PMIDs.")

    pooled = (
        agg.groupby(["year", "country"], as_index=False)["n_citations"].sum()
    )
    origins = sorted(
        {
            f"{p} ({c})"
            for p, (y, c) in seed_meta.items()
            if c
        }
    )
    mode = "cumulative" if cumulative else "annual"
    title = (
        f"Citation geography ({mode}) for {len(seed_meta)} seed PMIDs"
        + (f"<br><sup>Origins: {', '.join(origins[:12])}"
           + ("…" if len(origins) > 12 else "")
           + "</sup>" if origins else "")
    )
    zmax = max(int(pooled["n_citations"].max()), 1)
    fig = px.choropleth(
        pooled,
        locations="country",
        locationmode="country names",
        color="n_citations",
        hover_name="country",
        animation_frame="year",
        color_continuous_scale="YlOrRd",
        range_color=(0, zmax),
        title=title,
        labels={"n_citations": "Citing papers"},
    )
    fig.update_geos(
        showcountries=True,
        showcoastlines=True,
        showland=True,
        landcolor="rgb(245,245,245)",
        projection_type="natural earth",
    )
    fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=90, b=10))
    fig.write_html(out_html, include_plotlyjs="cdn")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pmids", nargs="*", help="Seed PMID(s) to trace")
    p.add_argument("--pmids-file", help="Text file with PMIDs (whitespace/comma)")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument(
        "--cumulative",
        action="store_true",
        help="Map cumulative citing papers up to each year (default: that year only)",
    )
    p.add_argument(
        "--combined",
        action="store_true",
        help="Also write one pooled map across all seeds",
    )
    args = p.parse_args()

    if not os.path.isfile(args.db):
        raise SystemExit(
            f"Missing {args.db}\nRun: python build_citation_geo.py"
        )

    pmids = parse_pmids(args)
    os.makedirs(args.out_dir, exist_ok=True)

    conn = sqlite3.connect(args.db)
    seed_meta = fetch_seed_meta(conn, pmids)
    cites = fetch_citations(conn, pmids)
    conn.close()

    # Merged CSV for these seeds (paper-ready table behind the figure).
    tag = pmids[0] if len(pmids) == 1 else f"{len(pmids)}seeds"
    trace_csv = os.path.join(args.out_dir, f"citation_geo_trace_{tag}.csv")
    write_trace_csv(trace_csv, seed_meta, cites)
    print(f"Wrote {trace_csv} ({len(cites):,} citing rows)")

    agg = aggregate_year_country(cites, cumulative=args.cumulative)
    agg_csv = os.path.join(args.out_dir, f"citation_geo_year_country_{tag}.csv")
    agg.to_csv(agg_csv, index=False)
    print(f"Wrote {agg_csv} ({len(agg):,} year×country rows)")

    for seed in pmids:
        sy, sc = seed_meta[seed]
        if not sc:
            print(f"  note: seed {seed} has no country in pmid_meta (still mapping citations)")
        sub = agg[agg["seed_pmid"] == seed] if not agg.empty else agg
        out_html = os.path.join(
            args.out_dir,
            f"citation_heatmap_{seed}"
            + ("_cumulative" if args.cumulative else "")
            + ".html",
        )
        plot_seed(seed, sy, sc, sub, out_html, args.cumulative)
        n = int(sub["n_citations"].sum()) if not sub.empty and not args.cumulative else (
            int(cites[cites["seed_pmid"] == seed].shape[0])
        )
        print(f"  {out_html}  (citing papers with country: {cites[cites['seed_pmid']==seed].shape[0]:,})")

    if args.combined and len(pmids) > 1:
        out_html = os.path.join(
            args.out_dir,
            f"citation_heatmap_{tag}"
            + ("_cumulative" if args.cumulative else "")
            + "_combined.html",
        )
        plot_combined(agg, seed_meta, out_html, args.cumulative)
        print(f"  {out_html}")


if __name__ == "__main__":
    main()
