# European Top Five Leagues: Performance Analytics

A team-season analysis of the Premier League, La Liga, Serie A, Bundesliga and Ligue 1 from 2010–11 to 2020–21. It examines which attacking, defensive and disciplinary indicators are associated with league performance, how scoring environments change, and how consistently clubs perform over time.

## Data and approach

The [source dataset](https://www.kaggle.com/datasets/jehanbhathena/big-5-european-football-leagues-stats) contains 1,078 team-season records across 55 league-seasons. The analysis checks team-season uniqueness and reconciles games and goal difference; official points are retained when they differ from wins and draws arithmetic. Per-game measures account for different season lengths. Rank percentiles and top-quartile comparisons account for league size.

Within-league-season Spearman correlations reduce confounding by competition and season. These are descriptive associations, not causal estimates or forecasts. Goals per recorded shot on target is an approximate scoring-efficiency ratio rather than an exact shot-conversion probability. Goals and goal difference are directly related to match outcomes and are not independent predictive evidence.

## Reproduce the analysis

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest -v test_league_analysis
python league_analysis.py
```

The analysis generates five charts, league-season summaries, team metrics, within-season associations, top-quartile comparisons and a consistency table for clubs with at least five recorded seasons in the same league.

## Power BI

The [interactive Power BI dashboard](https://app.powerbi.com/view?r=eyJrIjoiYzA3NzU3NGUtM2ZiNC00YzIyLTg5MTYtY2M3ZDc4YTkzNGRjIiwidCI6IjY2NjYxMWFjLTE1NjktNDhjYy1iYjg5LWY2MjZkY2JmMjkxMSJ9) and original PBIX remain available. The new Python analysis is independent of Power BI and does not require a dashboard service to reproduce its results. Data licence terms are separate from any source-code licence.
