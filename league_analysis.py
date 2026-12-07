"""Reproducible team-season football analysis across five European leagues."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/"datasets/Big 5 European football leagues teams stats.csv"
KEY=["competition","season","squad"]
BASE=["rank","games","wins","draws","losses","goals_for","goals_against","goal_diff","points","shots_on_target","shots_on_target_against","clean_sheets","saves","assists","cards_yellow","cards_red"]
FEATURES=["goals_for_pg","goals_against_pg","shots_on_target_pg","shots_on_target_against_pg","clean_sheet_rate","goals_per_shot_on_target","cards_yellow_pg","cards_red_pg"]
def load(path=SOURCE):
    raw=pd.read_csv(path)
    f=raw.copy()
    if not set(KEY+BASE).issubset(f):raise ValueError("Required columns missing")
    if f[KEY].isna().any().any() or f.duplicated(KEY).any():raise ValueError("Invalid team-season key")
    for c in BASE:f[c]=pd.to_numeric(f[c],errors="raise")
    core=["rank","games","wins","draws","losses","goals_for","goals_against","goal_diff","points"]
    if f[core].isna().any().any() or f.games.le(0).any():raise ValueError("Invalid core statistics")
    if not f.games.eq(f.wins+f.draws+f.losses).all():raise ValueError("Games do not reconcile")
    if not f.goal_diff.eq(f.goals_for-f.goals_against).all():raise ValueError("Goal difference does not reconcile")
    for c in ["goals_for","goals_against","shots_on_target","shots_on_target_against","cards_yellow","cards_red"]:f[c+"_pg"]=f[c]/f.games
    f["ppg"]=f.points/f.games
    f["clean_sheet_rate"]=f.clean_sheets/f.games
    f["goals_per_shot_on_target"]=f.goals_for/f.shots_on_target.where(f.shots_on_target>0)
    f["points_adjustment"]=f.points-(3*f.wins+f.draws)
    f["league_size"]=f.groupby(["competition","season"]).squad.transform("size")
    f["rank_percentile"]=1-(f["rank"]-1)/(f.league_size-1)
    f["top_quartile"]=f["rank"]<=np.ceil(f.league_size/4)
    return f,{"rows":len(raw),"missing":{c:int(raw[c].isna().sum()) for c in raw},"points_adjustment_rows":int(f.points_adjustment.ne(0).sum())}
def season_summary(f):
    g=f.groupby(["competition","season"],sort=True)
    return g.agg(teams=("squad","size"),team_games=("games","sum"),goals=("goals_for","sum"),mean_ppg=("ppg","mean"),ppg_sd=("ppg","std"),champion_ppg=("ppg","max")).assign(goals_per_match=lambda x:2*x.goals/x.team_games).reset_index()
def associations(f):
    rows=[]
    for (league,season),g in f.groupby(["competition","season"]):
        for c in FEATURES:
            x=g[[c,"ppg"]].dropna()
            if len(x)>=5 and x[c].nunique()>1 and x.ppg.nunique()>1:
                rows.append({"competition":league,"season":season,"metric":c,"n":len(x),"rho":float(spearmanr(x[c],x.ppg).statistic)})
    return pd.DataFrame(rows)
def run(path=SOURCE,out=ROOT/"results"):
    f,q=load(path);out.mkdir(parents=True,exist_ok=True)
    s=season_summary(f); a=associations(f)
    # compare within leagues and seasons; avoid pooling unnormalised totals
    a.to_csv(out/"within_season_associations.csv",index=False)
    s.to_csv(out/"league_seasons.csv",index=False)
    f.to_csv(out/"team_season_metrics.csv",index=False)
    top=f.groupby(["competition","top_quartile"])[FEATURES+["ppg"]].median().reset_index()
    top.to_csv(out/"top_quartile_comparison.csv",index=False)
    consistency=f.groupby(["competition","squad"]).agg(seasons=("season","nunique"),mean_ppg=("ppg","mean"),ppg_sd=("ppg","std"),mean_rank_percentile=("rank_percentile","mean")).reset_index()
    consistency.loc[consistency.seasons>=5].sort_values("mean_ppg",ascending=False).to_csv(out/"team_consistency.csv",index=False)
    report={"data":q,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"leagues":int(f.competition.nunique()),"seasons":int(f.season.nunique()),"league_seasons":len(s),"median_within_season_spearman":a.groupby("metric").rho.median().sort_values(ascending=False).to_dict(),"league_mean_goals_per_match":s.groupby("competition").goals_per_match.mean().to_dict(),"top_vs_other_ppg":f.groupby("top_quartile").ppg.median().to_dict()}
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):fig.savefig(out/name,dpi=160,bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for league,g in s.groupby("competition"):ax.plot(g.season,g.goals_per_match,marker="o",label=league)
    ax.set(title="Scoring environment by league and season",ylabel="Goals per match");ax.tick_params(axis="x",rotation=40);ax.legend(ncol=2,fontsize=8);save(fig,"scoring_trends.png")
    fig,ax=plt.subplots(figsize=(10,5))
    for league,g in s.groupby("competition"):ax.plot(g.season,g.ppg_sd,marker="o",label=league)
    ax.set(title="Competitive spread within each league",ylabel="Standard deviation of points per game");ax.tick_params(axis="x",rotation=40);ax.legend(ncol=2,fontsize=8);save(fig,"competitive_balance.png")
    fig,ax=plt.subplots(figsize=(10,6))
    med=a.groupby("metric").rho.median().sort_values();ax.barh([x.replace("_"," ") for x in med.index],med,color=["#b46d4d" if x<0 else "#246953" for x in med]);ax.axvline(0,color="#777",lw=1);ax.set(xlim=(-1,1),xlabel="Median within-league-season Spearman correlation",title="Performance indicators associated with points per game");save(fig,"kpi_associations.png")
    fig,ax=plt.subplots(figsize=(9,6))
    for league,g in f.groupby("competition"):ax.scatter(g.goals_for_pg,g.goals_against_pg,c=g.ppg,cmap="viridis",vmin=0,vmax=3,s=18,alpha=.65)
    fig.colorbar(ax.collections[0],ax=ax,label="Points per game");ax.set(xlabel="Goals scored per game",ylabel="Goals conceded per game",title="Attack, defence and season performance");save(fig,"attack_defence.png")
    fig,ax=plt.subplots(figsize=(9,5))
    group=[f.loc[f.top_quartile,"goals_per_shot_on_target"].dropna(),f.loc[~f.top_quartile,"goals_per_shot_on_target"].dropna()]
    ax.boxplot(group,tick_labels=["Top quartile","Other teams"],showfliers=False);ax.set(ylabel="Goals / recorded shots on target",title="Scoring efficiency by league position");save(fig,"scoring_efficiency.png")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))
    return report
if __name__=="__main__":run()
