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

## Results

The [validated execution](https://github.com/LeonardLeo/Analysing-Europes-Top-5-Leagues-and-Highlighting-Key-Performance-Indicators-for-Success/actions/runs/47787283085) reconciled all 1,078 team-season records. Ten rows had a recorded points total different from three points per win plus one per draw; the official recorded points are used. Yellow and red card counts were missing in 93 rows each; those observations are excluded only from relevant comparisons.

| League | Mean season goals per match |
| --- | ---: |
| Bundesliga | 2.958 |
| Premier League | 2.741 |
| Serie A | 2.738 |
| La Liga | 2.703 |
| Ligue 1 | 2.549 |

These figures give equal weight to each of the eleven seasons per league, not to every match in the entire period. The Bundesliga had the highest mean scoring rate. The median top-quartile team earned 1.941 points per game, compared with 1.184 among other teams.

| Indicator | Median within-season Spearman correlation with points per game |
| --- | ---: |
| Goals scored per game | 0.858 |
| Shots on target per game | 0.776 |
| Clean sheet rate | 0.698 |
| Goals per recorded shot on target | 0.590 |
| Yellow cards per game | −0.349 |
| Shots on target conceded per game | −0.716 |
| Goals conceded per game | −0.806 |

Associations are not causal or out-of-season predictions; the measures are calculated using the same season outcomes. Card data are less complete than scoring data.

## Analytical visualisations

### League scoring trends

![Average goals per match by league and season](docs/figures/scoring_trends.jpg)

### Competitive balance

![Dispersion of points per game by league and season](docs/figures/competitive_balance.jpg)

### Performance indicators

![Within-season rank correlations with points per game](docs/figures/kpi_associations.jpg)

### Attacking and defensive performance

![Team-season scoring and concession rates coloured by points per game](docs/figures/attack_defence.jpg)

### Scoring efficiency

![Comparison of scoring efficiency for top-quartile and other teams](docs/figures/scoring_efficiency.jpg)

The five images are generated from the verified Python run. The full-resolution figures and analytical tables are available in the [run outputs](https://github.com/LeonardLeo/Analysing-Europes-Top-5-Leagues-and-Highlighting-Key-Performance-Indicators-for-Success/actions/runs/47788149573/artifacts/16046066784).

## Power BI

The [interactive Power BI dashboard](https://app.powerbi.com/view?r=eyJrIjoiYzA3NzU3NGUtM2ZiNC00YzIyLTg5MTYtY2M3ZDc4YTkzNGRjIiwidCI6IjY2NjYxMWFjLTE1NjktNDhjYy1iYjg5LWY2MjZkY2JmMjkxMSJ9) and PBIX provide an interactive view of the results. The Python analysis is independent of Power BI and does not require a dashboard service to reproduce its results. Data licence terms are separate from any source-code licence.

## Next-season performance forecasting

The supplementary `next_season.py` experiment joins consecutive team-seasons within the same competition. It forecasts points per game using only previous-season statistics, compares a regularised linear model with previous-season persistence and a historical league mean, and selects regularisation using rolling validation on earlier seasons. The final two seasons are evaluated in chronological order. Teams without a consecutive previous season in that league are excluded and their count is reported. This is a returning-team forecast, not a forecast of a complete league table. Run `python -m unittest -v test_next_season` and `python next_season.py` to generate the prediction table, league-season error breakdown and two further charts.

### Verified forecasting results

The [chronological evaluation](https://github.com/LeonardLeo/Analysing-Europes-Top-5-Leagues-and-Highlighting-Key-Performance-Indicators-for-Success/actions/runs/47798250048) examined 841 consecutive team-season pairs, with 169 in the final two target seasons (2019–20 and 2020–21). Twenty-seven team-season observations without a consecutive preceding season in the same competition were excluded. Regularisation was selected on target seasons 2017–18 and 2018–19; each evaluated season was predicted using earlier seasons only.

| Method | MAE (points per game) | RMSE |
| --- | ---: | ---: |
| Regularised regression | 0.2243 | 0.2818 |
| Previous-season points per game | 0.2442 | 0.3056 |
| Historical league mean | 0.3679 | 0.4498 |

The regression reduced MAE by 8.1% compared with persistence. This is a chronological retrospective evaluation of returning teams, not an external validation or a full league-table forecast. Six automated tests passed. The [seven figures and analytical tables](https://github.com/LeonardLeo/Analysing-Europes-Top-5-Leagues-and-Highlighting-Key-Performance-Indicators-for-Success/actions/runs/47798250048/artifacts/16050592265) include the forecast error comparison, predicted-versus-observed scatter plot and league-season error slices.
