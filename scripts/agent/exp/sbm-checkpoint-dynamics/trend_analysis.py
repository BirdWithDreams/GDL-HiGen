import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t, spearmanr, theilslopes

directory=Path("exp/sbm-checkpoint-dynamics")
rows=list(csv.DictReader((directory/"checkpoint_means.csv").open()))
results=[]
for split in ("validation","test"):
    for start in (250,1000):
        subset=[row for row in rows if row["split"]==split and int(row["epoch"])>=start]
        epoch=np.array([int(row["epoch"]) for row in subset])
        x=epoch/1000
        design=np.column_stack([np.ones(len(x)),x-x.mean()])
        inverse=np.linalg.inv(design.T@design)
        for metric in ("degree","clustering","4orbits","spectral"):
            y=np.array([float(row[f"mmd_{metric}_mean"]) for row in subset])
            beta=np.linalg.lstsq(design,y,rcond=None)[0]
            residual=y-design@beta
            weighted=design*residual[:,None]
            meat=weighted.T@weighted
            # Newey-West HAC covariance, Bartlett weights, lag 2.
            for lag in (1,2):
                cross=weighted[lag:].T@weighted[:-lag]
                meat+=(1-lag/3)*(cross+cross.T)
            covariance=inverse@meat@inverse*len(x)/(len(x)-2)
            se=np.sqrt(covariance[1,1])
            critical=t.ppf(.975,len(x)-2)
            p=float(2*t.sf(abs(beta[1]/se),len(x)-2))
            robust=theilslopes(y,x)
            results.append(dict(split=split,start_epoch=start,end_epoch=5000,n=len(x),metric=metric,
                slope_per_1000=float(beta[1]),ci95_low=float(beta[1]-critical*se),ci95_high=float(beta[1]+critical*se),
                hac_p_two_sided=p,spearman_epoch_rho=float(spearmanr(x,y).statistic),
                theil_sen_slope_per_1000=float(robust.slope),
                first_5_mean=float(y[:5].mean()),last_5_mean=float(y[-5:].mean()),
                first_to_last5_change_percent=float((y[-5:].mean()/y[:5].mean()-1)*100)))
order=np.argsort([r["hac_p_two_sided"] for r in results])
adjusted=np.maximum.accumulate([(len(results)-rank)*results[index]["hac_p_two_sided"] for rank,index in enumerate(order)])
for index,value in zip(order,adjusted):
    results[index]["holm_p"]=float(min(value,1))
    results[index]["declining_after_holm_0_05"]=bool(results[index]["slope_per_1000"]<0 and value<.05)
with (directory/"trend_analysis.csv").open("w",newline="") as file:
    writer=csv.DictWriter(file,fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
(directory/"trend_analysis.json").write_text(json.dumps({
    "method":"OLS slope per 1000 epochs, Newey-West HAC lag 2 with Bartlett weights and n/(n-2) correction; t reference with n-2 degrees of freedom. Holm adjustment across all 16 two-sided tests.",
    "windows":"250-5000 (20 checkpoints) and 1000-5000 (17 checkpoints), chosen to check early change versus sustained progress.",
    "limitations":"One training trajectory; short series; inference approximate. Seeds are averaged within checkpoints, not treated as independent training runs.",
    "source":"https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html",
    "results":results},indent=2)+"\n")
for r in results:
    print(r["split"],r["start_epoch"],r["metric"],"slope",f'{r["slope_per_1000"]:.7f}',"CI",f'[{r["ci95_low"]:.7f}, {r["ci95_high"]:.7f}]',"p",f'{r["hac_p_two_sided"]:.4f}',"Holm",f'{r["holm_p"]:.4f}',"TheilSen",f'{r["theil_sen_slope_per_1000"]:.7f}')
