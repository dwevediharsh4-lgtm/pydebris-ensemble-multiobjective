"""Steps 07–11: historical TLE agreement, not independent physical validation."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_project import MODELS, ensemble
ROOT = Path(__file__).resolve().parent
NAMES = MODELS + ['Arithmetic','Geometric','Median','Weighted_example','Optimal','Regularized']
LAM = np.r_[0., np.logspace(-5,1,13)]
PRIOR = np.ones(3)/3

def fit(x,y,lam=0):
    # Scaling prevents premature convergence on densities of order 1e-8.
    s=max(np.max(np.abs(y)),np.max(np.abs(x)),1e-30)
    a,b=x/s,y/s
    def loss(w): return np.mean((a@w-b)**2)+lam*np.sum((w-PRIOR)**2)
    def jac(w): return 2*a.T@(a@w-b)/len(b)+2*lam*(w-PRIOR)
    r=minimize(loss,PRIOR,jac=jac,method='SLSQP',bounds=[(0,1)]*3,
               constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(3)}],options={'ftol':1e-13,'maxiter':500})
    if not r.success or abs(r.x.sum()-1)>1e-8: raise RuntimeError(r.message)
    return r.x

def tune(x,y):
    # Inner contiguous folds, exclusively within the supplied training set.
    scores=[]
    for lam in LAM:
        err=[]
        for test in np.array_split(np.arange(len(y)),3):
            train=np.setdiff1d(np.arange(len(y)),test)
            err.extend(x[test]@fit(x[train],y[train],lam)-y[test])
        scores.append(np.sqrt(np.mean(np.square(err))))
    return LAM[np.argmin(scores)],np.array(scores)

def metrics(p,y):
    e=p-y[:,None]
    return pd.DataFrame({'method':NAMES,'rmse_km3':np.sqrt(np.mean(e**2,axis=0)), 'mae_km3':np.mean(abs(e),axis=0),'max_error_km3':np.max(abs(e),axis=0),'nrmse_by_mean':np.sqrt(np.mean(e**2,axis=0))/max(np.mean(abs(y)),1e-30)})

def run():
    out=ROOT/'results'/'optimization';out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(ROOT/'data/published_curves.csv');d=d[d.threshold_mm==100].pivot(index='altitude_km',columns='model',values='density_km3').sort_index().dropna(subset=MODELS+['TLE'])
    h=d.index.to_numpy();x=d[MODELS].to_numpy();y=d.TLE.to_numpy();n=len(y)
    w=fit(x,y);lam,scores=tune(x,y);wr=fit(x,y,lam)
    base=np.column_stack([x,ensemble(x)]); full=np.column_stack([base,x@w,x@wr]); pred=np.column_stack([base,np.full((n,2),np.nan)])
    assert np.mean((x@w-y)**2)<=min(np.mean((x-y[:,None])**2,axis=0))+1e-25
    rows=[]
    for k,test in enumerate(np.array_split(np.arange(n),4),1):
        train=np.setdiff1d(np.arange(n),test); l,_=tune(x[train],y[train]); a=fit(x[train],y[train]); b=fit(x[train],y[train],l)
        pred[test,-2:]=np.column_stack([x[test]@a,x[test]@b]); rows.append([k,h[test[0]],h[test[-1]],l,*a,*b])
    pd.DataFrame(rows,columns=['fold','test_min_km','test_max_km','lambda',*['optimal_'+m for m in MODELS],*['regularized_'+m for m in MODELS]]).to_csv(out/'fold_weights.csv',index=False)
    for name,p in [('in_sample',full),('blocked_cv',pred)]:
        metrics(p,y).to_csv(out/f'{name}_metrics.csv',index=False)
        pd.DataFrame(p,columns=NAMES).assign(altitude_km=h,TLE=y).to_csv(out/f'{name}_predictions.csv',index=False)
    pd.DataFrame({'model':MODELS,'optimal':w,'regularized':wr}).to_csv(out/'full_weights.csv',index=False)
    pd.DataFrame({'lambda':LAM,'inner_cv_rmse':scores}).to_csv(out/'regularization.csv',index=False)
    grid=np.array([(i/20,j/20,(20-i-j)/20) for i in range(21) for j in range(21-i)])
    loss=np.mean((x@grid.T-y[:,None])**2,axis=0);pd.DataFrame(grid,columns=MODELS).assign(mse=loss).to_csv(out/'simplex.csv',index=False)
    assert np.mean((x@w-y)**2)<=loss.min()+1e-25
    # Moving blocks of four consecutive retained samples; do not bridge missing altitude bins.
    blocks=[np.arange(i,i+4) for i in range(n-3) if np.allclose(np.diff(h[i:i+4]),50)]
    if not blocks: raise ValueError('No contiguous bootstrap blocks')
    rng=np.random.default_rng(42); boot=[]
    for _ in range(1000):
        idx=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=int(np.ceil(n/4)))])[:n]
        boot.append(fit(x[idx],y[idx]))
    boot=np.array(boot);pd.DataFrame(boot,columns=MODELS).to_csv(out/'bootstrap_weights.csv',index=False)
    pd.DataFrame({'model':MODELS,'median':np.median(boot,axis=0),'sd':boot.std(0),'p2_5':np.quantile(boot,.025,axis=0),'p97_5':np.quantile(boot,.975,axis=0)}).to_csv(out/'bootstrap_summary.csv',index=False)
    def save(name): plt.tight_layout();plt.savefig(out/(name+'.png'),dpi=180);plt.close()
    plt.figure();plt.bar(np.arange(3)-.18,w,.36,label='Optimal');plt.bar(np.arange(3)+.18,wr,.36,label='Regularized');plt.xticks(range(3),MODELS);plt.ylabel('Weight');plt.legend();save('optimal_weights')
    plt.figure();sc=plt.scatter(grid[:,0],grid[:,1],c=np.sqrt(loss));plt.colorbar(sc,label='Training RMSE');plt.scatter(w[0],w[1],marker='*',s=150,label='SLSQP');plt.xlabel('MASTER weight');plt.ylabel('ORDEM weight');plt.legend();save('simplex')
    plt.figure();
    for i,m in enumerate(MODELS):plt.plot(h,x[:,i],label=m)
    plt.plot(h,y,'k:',label='TLE');plt.plot(h,full[:,-2],'--',label='Optimal');plt.plot(h,full[:,-1],'-.',label='Regularized');plt.xlabel('Altitude (km)');plt.ylabel('Density (objects/km³)');plt.legend();save('optimized_comparison')
    plt.figure();plt.plot(LAM,scores,'o-');plt.xscale('symlog',linthresh=1e-5);plt.xlabel('Regularization parameter');plt.ylabel('Inner CV RMSE');save('regularization')
    plt.figure();plt.bar(NAMES,metrics(pred,y).rmse_km3);plt.xticks(rotation=65,ha='right');plt.ylabel('Held-out RMSE');save('cross_validation')
    plt.figure();plt.boxplot(boot);plt.xticks(range(1,4),MODELS);plt.ylabel('Resampled weight');save('bootstrap')
    plt.figure();a=metrics(pred,y);plt.bar(np.arange(9)-.18,a.rmse_km3,.36,label='RMSE');plt.bar(np.arange(9)+.18,a.mae_km3,.36,label='MAE');plt.xticks(range(9),NAMES,rotation=65,ha='right');plt.legend();save('consolidated')
    best=a.loc[a.rmse_km3.idxmin(),'method'];(out/'summary.txt').write_text(f'Common directly digitized samples: {n}\nSelected full-data lambda: {lam}\nBest held-out RMSE: {best}\nHistorical TLE agreement only; no independent accuracy claim. Bootstrap describes sensitivity, not physical uncertainty.\n')
    print('Optimization complete:',best,'has lowest held-out RMSE.')
if __name__=='__main__':run()
