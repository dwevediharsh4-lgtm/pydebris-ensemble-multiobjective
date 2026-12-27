"""Final extension: convex-envelope diagnostic and nonnegative calibration.
All fitted coefficients use training data only for held-out evaluation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_project import MODELS, ensemble
from run_optimization import fit, tune, NAMES
ROOT = Path(__file__).resolve().parent
NEW = ['Calibrated '+m for m in MODELS]+['BCNE (NNLS)']

def calibrate(x,y):
    # Common scaling improves numerical conditioning without changing the objective.
    s=max(np.max(abs(x)),np.max(abs(y)),1e-30)
    a,b=x/s,y/s
    den=np.sum(a*a,axis=0)
    c=np.maximum(0,np.divide(a.T@b,den,out=np.zeros(3),where=den>0))
    beta,_=nnls(a,b)
    return c,beta

def predictions(x,c,beta):
    return np.column_stack([x*c,x@beta])

def run():
    out=ROOT/'results'/'bias_correction';out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(ROOT/'data'/'published_curves.csv')
    d=d[d.threshold_mm==100].pivot(index='altitude_km',columns='model',values='density_km3').sort_index().dropna(subset=MODELS+['TLE'])
    h=d.index.to_numpy();x=d[MODELS].to_numpy();y=d.TLE.to_numpy();n=len(y)
    lo=x.min(1);hi=x.max(1);lb=np.maximum.reduce([lo-y,y-hi,np.zeros(n)])
    category=np.where(y<lo,'below',np.where(y>hi,'above','inside'))
    bound=np.sqrt(np.mean(lb**2))
    pd.DataFrame(dict(altitude_km=h,TLE=y,minimum=lo,maximum=hi,category=category,absolute_error_lower_bound=lb)).to_csv(out/'envelope.csv',index=False)
    pd.DataFrame([dict(n=n,below_pct=100*np.mean(category=='below'),inside_pct=100*np.mean(category=='inside'),above_pct=100*np.mean(category=='above'),rmse_lower_bound=bound)]).to_csv(out/'envelope_summary.csv',index=False)
    names=NAMES+NEW; base=np.column_stack([x,ensemble(x)])
    cv=np.column_stack([base,np.full((n,6),np.nan)])
    rows=[]
    def record(label,c,beta):
        total=beta.sum();w=beta/total if total>0 else np.full(3,np.nan)
        rows.append([label,*c,*beta,total,*w])
    c,beta=calibrate(x,y);record('full_fit',c,beta)
    w=fit(x,y);lam,_=tune(x,y);wr=fit(x,y,lam)
    full=np.column_stack([base,x@w,x@wr,predictions(x,c,beta)])
    assert np.sqrt(np.mean((x@w-y)**2))>=bound-1e-15
    assert np.linalg.norm(x@beta-y)<=min(np.linalg.norm(x[:,j]*c[j]-y) for j in range(3))+1e-15
    for k,test in enumerate(np.array_split(np.arange(n),4),1):
        train=np.setdiff1d(np.arange(n),test)
        a,b=calibrate(x[train],y[train]);record(f'fold_{k}',a,b)
        l,_=tune(x[train],y[train]);cv[test,7:]=np.column_stack([x[test]@fit(x[train],y[train]),x[test]@fit(x[train],y[train],l),predictions(x[test],a,b)])
    assert np.isfinite(cv).all() and (cv>=-1e-15).all()
    pd.DataFrame(rows,columns=['fit',*['scale_'+m for m in MODELS],*['beta_'+m for m in MODELS],'total_scale',*['relative_weight_'+m for m in MODELS]]).to_csv(out/'coefficients.csv',index=False)
    def metrics(p):
        e=p-y[:,None];rmse=np.sqrt(np.mean(e**2,0))
        return pd.DataFrame(dict(method=names,rmse_km3=rmse,mae_km3=np.mean(abs(e),0),mean_signed_bias_km3=e.mean(0),max_error_km3=np.max(abs(e),0),nrmse_by_mean=rmse/max(np.mean(abs(y)),1e-30)))
    for label,p in [('in_sample',full),('held_out',cv)]:
        metrics(p).to_csv(out/f'{label}_metrics.csv',index=False)
        pd.DataFrame(p,columns=names).assign(altitude_km=h,TLE=y).to_csv(out/f'{label}_predictions.csv',index=False)
    def save(name):
        plt.tight_layout();plt.savefig(out/(name+'.png'),dpi=200);plt.close()
    def axes():
        plt.xlabel('Altitude (km)',fontweight='bold');plt.ylabel('Spatial density (objects/km³)',fontweight='bold');plt.legend(fontsize=8)
    plt.figure();plt.fill_between(h,lo,hi,alpha=.25,label='Convex envelope');plt.plot(h,y,'k.-',label='TLE reference');axes();save('21_convex_envelope')
    plt.figure();plt.plot(h,lb,'o-');plt.xlabel('Altitude (km)');plt.ylabel('Absolute error lower bound (objects/km³)');save('22_error_lower_bound')
    plt.figure();plt.plot(h,y,'k.-',label='TLE reference');
    for j in [0,7,9,12]:plt.plot(h,cv[:,j],label=names[j])
    axes();save('23_held_out_predictions')
    plt.figure();plt.bar(MODELS,beta);plt.ylabel('Nonnegative coefficient');plt.title(f'Full-data calibration scale = {beta.sum():.3f}');save('24_coefficients')
    m=metrics(cv);plt.figure(figsize=(10,5));idx=np.arange(len(names));plt.bar(idx-.18,m.rmse_km3,.36,label='RMSE');plt.bar(idx+.18,m.mae_km3,.36,label='MAE');plt.xticks(idx,names,rotation=55,ha='right');plt.ylabel('Error (objects/km³)');plt.legend();save('25_final_comparison')
    best=m.loc[m.rmse_km3.idxmin(),'method'];bestcal=m.iloc[9:12].sort_values('rmse_km3').iloc[0];bc=m.iloc[-1].rmse_km3
    (out/'summary.txt').write_text(f'Common direct samples: {n}\nOutside envelope: {100*np.mean(category!="inside"):.2f}%\nPointwise convex RMSE lower bound: {bound:.6e}\nBest held-out method: {best}\nBCNE held-out RMSE: {bc:.6e}\nBest calibrated individual: {bestcal.method}, RMSE {bestcal.rmse_km3:.6e}\nHistorical digitized reference agreement only; not independent physical validation. NNLS is an established technique.\n')
    print('Final extension complete. Best held-out method:',best)
if __name__=='__main__':run()
