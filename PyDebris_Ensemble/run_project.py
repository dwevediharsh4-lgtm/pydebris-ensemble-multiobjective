"""Historical model comparison; ensemble spread is not a confidence interval."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
MODELS=['MASTER2009','ORDEM2000','SDEEM2015']

def ensemble(x):
    return np.column_stack([x.mean(1), np.exp(np.log(np.maximum(x,1e-300)).mean(1))*(x>0).all(1),np.median(x,axis=1),x@np.array([.5,.25,.25])])

def run():
    out=ROOT/'results';out.mkdir(exist_ok=True)
    data=pd.read_csv(ROOT/'data/published_curves.csv'); summaries=[]; checks=[]; heat=[]
    for size,group in data.groupby('threshold_mm'):
        raw=group.pivot(index='altitude_km',columns='model',values='density_km3').sort_index(); d=raw.interpolate(method='index',limit_area='inside'); d=d.dropna(subset=MODELS); h=d.index.to_numpy(); x=d[MODELS].to_numpy(); assert np.isfinite(x).all() and (x>=0).all()
        e=ensemble(x); low=x.min(1); high=x.max(1); assert np.all(e>=low[:,None]-1e-15) and np.all(e<=high[:,None]+1e-15)
        names=['Arithmetic','Geometric','Median','Weighted_example']; result=d.copy(); result[names]=e;result['min']=low;result['max']=high;result['spread_sd']=x.std(1); result['imputed_model_count']=raw.loc[d.index,MODELS].isna().sum(1)
        fig,ax=plt.subplots();
        for m in MODELS: ax.plot(h,d[m],label=m)
        if 'TLE' in d: ax.plot(h,d.TLE,':',label='TLE-derived reference')
        ax.fill_between(h,low,high,alpha=.18,label='Model range');ax.plot(h,e[:,0],'k--',label='Arithmetic ensemble');ax.set(xlabel='Altitude (km)',ylabel='Spatial density (km$^{-3}$)',title=f'Debris ≥ {size} mm');
        if size==1: ax.set_yscale('log')
        ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/f'comparison_{size}mm.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(); pair=[]
        for i,j in combinations(range(3),2):
            den=x[:,i]+x[:,j]; v=np.divide(200*abs(x[:,i]-x[:,j]),den,out=np.full(len(h),np.nan),where=den>0); label=MODELS[i]+' vs '+MODELS[j];result[label]=v;pair.append(v);ax.plot(h,v,label=label);summaries.append(dict(threshold_mm=size,pair=label,mean_disagreement_pct=np.nanmean(v),max_disagreement_pct=np.nanmax(v)))
        ax.set(xlabel='Altitude (km)',ylabel='Symmetric disagreement (%)',ylim=(0,205));ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/f'disagreement_{size}mm.png',dpi=180);plt.close(fig)
        heat.append(pd.Series(np.nanmean(pair,axis=0),index=h,name=size))
        fig,ax=plt.subplots();
        for i,n in enumerate(names): ax.plot(h,e[:,i],label=n)
        ax.set(xlabel='Altitude (km)',ylabel='Spatial density (km$^{-3}$)');ax.legend();fig.tight_layout();fig.savefig(out/f'ensemble_{size}mm.png',dpi=180);plt.close(fig)
        weights=np.array([(i/20,j/20,1-(i+j)/20) for i in range(21) for j in range(21-i)]); predictions=x@weights.T; assert np.allclose(predictions.min(1),low) and np.allclose(predictions.max(1),high)
        # Integrated shell counts are illustrative; use common bin centers and 50 km shells.
        volume=4*np.pi/3*((6371+h+25)**3-(6371+h-25)**3); counts=volume@predictions
        pd.DataFrame(dict(w_master=weights[:,0],w_ordem=weights[:,1],w_sdeem=weights[:,2],integrated_count=counts)).to_csv(out/f'weights_{size}mm.csv',index=False)
        fig,ax=plt.subplots(); sc=ax.scatter(weights[:,0],weights[:,1],c=counts);fig.colorbar(sc,ax=ax,label='Estimated count in retained shells');ax.set(xlabel='MASTER weight',ylabel='ORDEM weight');fig.tight_layout();fig.savefig(out/f'weights_{size}mm.png',dpi=180);plt.close(fig)
        if 'TLE' in d:
            for n in MODELS+names:
                valid=raw.loc[d.index,'TLE'].notna() & raw.loc[d.index,MODELS].notna().all(1); err=result.loc[valid,n]-result.loc[valid,'TLE'];checks.append(dict(method=n,n=len(err),rmse_km3=np.sqrt(np.mean(err**2)),mae_km3=np.mean(abs(err))))
        result.to_csv(out/f'profiles_{size}mm.csv')
    pd.DataFrame(summaries).to_csv(out/'pairwise_summary.csv',index=False);pd.DataFrame(checks).to_csv(out/'tle_reference_comparison.csv',index=False)
    z=pd.DataFrame(heat).sort_index(axis=1);fig,ax=plt.subplots();im=ax.imshow(z,aspect='auto',vmin=0,vmax=200,extent=[z.columns.min()-25,z.columns.max()+25,len(z)-.5,-.5]);ax.set_yticks(range(len(z)),labels=z.index);ax.set(xlabel='Altitude (km)',ylabel='Threshold (mm)');fig.colorbar(im,ax=ax,label='Mean pairwise disagreement (%)');fig.tight_layout();fig.savefig(out/'disagreement_heatmap.png',dpi=180);plt.close(fig)
    print('Completed. Numerical consistency checks passed. See results/.')
if __name__=='__main__':
    run()
    from run_optimization import run as optimize
    optimize()
    from run_bias_correction import run as bias_correct
    bias_correct()

    from run_multiobjective import run as multiobjective
    multiobjective()
