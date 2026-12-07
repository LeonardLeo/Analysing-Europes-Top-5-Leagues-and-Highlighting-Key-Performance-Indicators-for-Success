"""Forecast next-season points per game using only preceding-season information."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from league_analysis import load,ROOT

PREDICTORS=["ppg","goals_for_pg","goals_against_pg","shots_on_target_pg","shots_on_target_against_pg","clean_sheet_rate","rank_percentile"]

def consecutive(f):
    f=f.copy()
    f["year"]=f.season.str.extract(r"^(\d{4})")[0].astype(int)
    past=f[["competition","squad","year",*PREDICTORS]].copy()
    past["year"]+=1
    actual=f[["competition","squad","year","ppg"]].rename(columns={"ppg":"actual"})
    return past.merge(actual,on=["competition","squad","year"],validate="one_to_one").sort_values(["year","competition","squad"]).reset_index(drop=True)

def fit_predict(train,test,alpha):
    # Fit imputation and scaling on the earlier seasons alone.
    x=train[PREDICTORS];z=test[PREDICTORS]
    med=x.median().fillna(0)
    x=x.fillna(med);z=z.fillna(med)
    mean=x.mean();scale=x.std(ddof=0).replace(0,1)
    x=(x-mean)/scale;z=(z-mean)/scale
    a=np.column_stack([np.ones(len(x)),x.to_numpy()])
    b=np.column_stack([np.ones(len(z)),z.to_numpy()])
    penalty=np.diag([0]+[alpha]*len(PREDICTORS))
    coeff=np.linalg.solve(a.T@a+penalty,a.T@train.actual.to_numpy())
    return np.clip(b@coeff,0,3)

def mae(y,p):return float(np.mean(np.abs(np.asarray(y)-np.asarray(p))))

def run():
    f,_=load();pairs=consecutive(f)
    years=sorted(pairs.year.unique())
    holdout=years[-2:];validation=years[-4:-2]
    scores={}
    for alpha in (1,10,100):
        scores[str(alpha)]=float(np.mean([mae(pairs.loc[pairs.year.eq(y),"actual"],fit_predict(pairs.loc[pairs.year.lt(y)],pairs.loc[pairs.year.eq(y)],alpha)) for y in validation]))
    selected=int(min(scores,key=scores.get))
    pieces=[]
    for y in holdout:
        tr=pairs.loc[pairs.year.lt(y)];te=pairs.loc[pairs.year.eq(y)].copy()
        assert tr.year.max()<te.year.min()
        te["ridge"]=fit_predict(tr,te,selected);te["persistence"]=te.ppg
        te["league_mean"]=te.competition.map(tr.groupby("competition").actual.mean()).fillna(tr.actual.mean())
        pieces.append(te)
    held=pd.concat(pieces)
    results={k:{"mae":mae(held.actual,held[k]),"rmse":float(np.sqrt(np.mean((held.actual-held[k])**2)))} for k in ["ridge","persistence","league_mean"]}
    slices=[]
    for (league,year),g in held.groupby(["competition","year"]):
        slices.append({"competition":league,"year":int(year),"n":len(g),**{k:mae(g.actual,g[k]) for k in results}})
    report={"consecutive_pairs":len(pairs),"test_pairs":len(held),"excluded_test_team_seasons":int(f.season.str[:4].astype(int).isin(holdout).sum()-len(held)),"validation_years":[int(y) for y in validation],"holdout_years":[int(y) for y in holdout],"selected_alpha":selected,"validation_mae":scores,"test_metrics":results,"by_league_year":slices}
    out=ROOT/"results";out.mkdir(exist_ok=True)
    held.to_csv(out/"next_season_predictions.csv",index=False)
    (out/"next_season.json").write_text(json.dumps(report,indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(9,4.5),constrained_layout=True)
    names=["Ridge","Previous season PPG","Historical league mean"]
    ax.barh(names,[v["mae"] for v in results.values()],color=["#246953","#819b90","#aab5b0"])
    ax.set(title="Next-season points per game: chronological evaluation",xlabel="Mean absolute error (points per game)")
    fig.savefig(out/"next_season_forecast.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,6),constrained_layout=True)
    for league,g in held.groupby("competition"):ax.scatter(g.actual,g.ridge,s=20,alpha=.7,label=league)
    ax.plot([0,3],[0,3],linestyle="--",color="#777");ax.set(xlabel="Observed points per game",ylabel="Predicted points per game",title="Next-season predictions for returning teams",xlim=(0,3),ylim=(0,3));ax.legend(fontsize=8)
    fig.savefig(out/"next_season_calibration.png",dpi=160);plt.close(fig)
    print(json.dumps(report,indent=2))
if __name__=="__main__":run()
