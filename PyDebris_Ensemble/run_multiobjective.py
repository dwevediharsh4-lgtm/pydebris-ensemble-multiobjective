"""MO-BCNE: deterministic epsilon-constraint convex optimization, training-only selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize, nnls
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_project import MODELS
ROOT=Path(__file__).resolve().parent
LABELS=['RMSE','Absolute bias','Maximum error']
METHODS=['BCNE (NNLS)','MO minimum bias','MO minimax','MO compromise']
GRID=11

def objectives(a,b,z):
    e=a@z-b
    return np.array([np.sqrt(np.mean(e**2)),abs(e.mean()),np.max(abs(e))])

def front(x,y):
    # Scale all densities together using training data only.
    s=max(np.max(abs(x)),np.max(abs(y)),1e-30); a=x/s;b=y/s
    m=a.mean(0); q=b.mean(); n=len(b)
    z0=nnls(a,b)[0]
    def linear_anchor(kind):
        A=np.vstack([m,-m]) if kind==1 else np.vstack([a,-a])
        B=np.array([q,-q]) if kind==1 else np.r_[b,-b]
        r=linprog([0,0,0,1],A_ub=np.column_stack([A,-np.ones(len(B))]),b_ub=B,bounds=[(0,None)]*4,method='highs')
        if not r.success: raise RuntimeError(r.message)
        return r.x[:3]
    def solve(eb,em):
        A=np.vstack([m,-m,a,-a]); B=np.r_[q+eb,-q+eb,b+em,-b+em]+1e-9
        feasible=linprog(np.zeros(3),A_ub=A,b_ub=B,bounds=[(0,None)]*3,method='highs')
        if feasible.status==2:return None
        if not feasible.success:raise RuntimeError(feasible.message)
        r=minimize(lambda z:np.mean((a@z-b)**2),feasible.x,jac=lambda z:2*a.T@(a@z-b)/n,bounds=[(0,None)]*3,constraints=[{'type':'ineq','fun':lambda z:B-A@z,'jac':lambda z:-A}],method='SLSQP',options={'ftol':1e-13,'maxiter':500})
        if not r.success or np.max(A@r.x-B)>1e-7:raise RuntimeError('QP: '+r.message)
        return np.maximum(r.x,0)
    z1=linear_anchor(1);z2=linear_anchor(2)
    # Tie-break LP anchors by minimizing MSE at their optimal primary objective.
    # A finite loose bound is available from the LP solution itself.
    v1=objectives(a,b,z1);v2=objectives(a,b,z2)
    z1=solve(v1[1]+1e-8,v1[2]+1e-8);z2=solve(v2[1]+1e-8,v2[2]+1e-8)
    anchors=np.array([z0,z1,z2]); payoff=np.array([objectives(a,b,z) for z in anchors]); low=payoff.min(0); high=payoff.max(0)
    # Cover the anchor-defined trade-off region; not a claim of exhaustive Pareto coverage.
    candidates=list(anchors); infeasible=0
    for eb in np.linspace(low[1],high[1],GRID):
        for em in np.linspace(low[2],high[2],GRID):
            z=solve(eb,em)
            if z is None:infeasible+=1
            else:candidates.append(z)
    z=np.array(candidates); f=np.array([objectives(a,b,t) for t in z]); keep=[]
    tol=1e-8
    for i,v in enumerate(f):
        dominated=np.any(np.all(f<=v+tol,axis=1)&np.any(f<v-tol,axis=1))
        if not dominated and not any(np.max(abs(f[j]-v))<=tol for j in keep):keep.append(i)
    z=z[keep];f=f[keep]; span=f.max(0)-f.min(0); active=span>tol
    dist=np.linalg.norm((f[:,active]-f.min(0)[active])/span[active],axis=1)
    best=np.argmin(dist)
    assert np.all(z>=0) and len(z)>0
    return anchors,z,f*s,payoff*s,z[best],dist,infeasible

def run():
    out=ROOT/'results'/'multiobjective';out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(ROOT/'data/published_curves.csv');d=d[d.threshold_mm==100].pivot(index='altitude_km',columns='model',values='density_km3').sort_index().dropna(subset=MODELS+['TLE'])
    h=d.index.to_numpy();x=d[MODELS].to_numpy();y=d.TLE.to_numpy();n=len(y)
    cv=np.full((n,4),np.nan); rows=[]; fronts=[]; payoffs=[]; diagnostics=[]; fold_id=np.zeros(n,int)
    for k,test in [(0,np.arange(n))]+list(enumerate(np.array_split(np.arange(n),4),1)):
        train=np.arange(n) if k==0 else np.setdiff1d(np.arange(n),test)
        anchors,z,f,pay,best,dist,inf=front(x[train],y[train]); coeff=np.vstack([anchors,best]); pred=x[test]@coeff.T
        if k:cv[test]=pred;fold_id[test]=k
        else:full=pred;ff=f;bb=objectives(x,y,best)
        for name,c in zip(METHODS,coeff):rows.append([k,name,*c,c.sum(),*objectives(x[train],y[train],c)])
        for c,v,di in zip(z,f,dist):fronts.append([k,*c,*v,di])
        for name,v in zip(METHODS[:3],pay):payoffs.append([k,name,*v])
        diagnostics.append([k,len(train),len(test),GRID**2,inf,len(z)])
    assert np.isfinite(cv).all()
    cols=['beta_'+m for m in MODELS]; obj=['rmse','absolute_bias','max_error']
    pd.DataFrame(rows,columns=['fold','method',*cols,'scale',*obj]).to_csv(out/'coefficients.csv',index=False)
    pd.DataFrame(fronts,columns=['fold',*cols,*obj,'ideal_distance']).to_csv(out/'pareto_fronts.csv',index=False)
    pd.DataFrame(payoffs,columns=['fold','method',*obj]).to_csv(out/'payoff_matrix.csv',index=False)
    pd.DataFrame(diagnostics,columns=['fold','training_n','evaluation_n','grid_points','infeasible_points','nondominated_points']).to_csv(out/'diagnostics.csv',index=False)
    def metrics(p):
        e=p-y[:,None];return pd.DataFrame(dict(method=METHODS,rmse_km3=np.sqrt(np.mean(e**2,0)),mae_km3=np.mean(abs(e),0),mean_signed_bias_km3=e.mean(0),absolute_bias_km3=abs(e.mean(0)),max_error_km3=np.max(abs(e),0)))
    for label,p in [('held_out',cv),('in_sample',full)]:
        metrics(p).to_csv(out/f'{label}_metrics.csv',index=False)
        pd.DataFrame(p,columns=METHODS).assign(altitude_km=h,TLE=y,fold=fold_id if label=='held_out' else 0).to_csv(out/f'{label}_predictions.csv',index=False)
    def save(fig,name):fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=200);plt.close(fig)
    fig=plt.figure();ax=fig.add_subplot(projection='3d');ax.scatter(*(ff.T*1e9),label='Sampled front');ax.scatter(*(bb*1e9),marker='*',s=120,label='Compromise');ax.set(xlabel='RMSE',ylabel='Absolute bias',zlabel='Maximum error',title='Full-data trade-offs (10⁻⁹ objects/km³)');ax.legend();save(fig,'26_pareto_3d')
    fig,axs=plt.subplots(1,3,figsize=(12,4));
    for ax,(i,j) in zip(axs,[(0,1),(0,2),(1,2)]):ax.scatter(ff[:,i]*1e9,ff[:,j]*1e9);ax.scatter(bb[i]*1e9,bb[j]*1e9,marker='*',s=120);ax.set(xlabel=LABELS[i],ylabel=LABELS[j])
    fig.suptitle('Full-data objective trade-offs (10⁻⁹ objects/km³)');save(fig,'27_pairwise_tradeoffs')
    fig,ax=plt.subplots(); vals=np.array([objectives(x,y,c) for c in np.array([r[2:5] for r in rows if r[0]==0])])*1e9;idx=np.arange(3)
    for i,name in enumerate(METHODS):ax.bar(idx+(i-1.5)*.2,vals[i],.2,label=name)
    ax.set_xticks(idx,LABELS);ax.set_ylabel('Error (10⁻⁹ objects/km³)');ax.legend(fontsize=8);save(fig,'28_selected_solutions')
    fig,ax=plt.subplots();ax.plot(h,y,'k.-',label='TLE reference');
    for i in [0,3]:ax.plot(h,cv[:,i],label=METHODS[i])
    ax.set(xlabel='Altitude (km)',ylabel='Spatial density (objects/km³)');ax.legend();save(fig,'29_held_out_predictions')
    m=metrics(cv);fig,ax=plt.subplots(figsize=(9,4));idx=np.arange(4)
    for i,key in enumerate(['rmse_km3','absolute_bias_km3','max_error_km3']):ax.bar(idx+(i-1)*.25,m[key]*1e9,.25,label=LABELS[i])
    ax.set_xticks(idx,METHODS,rotation=15);ax.set_ylabel('Held-out error (10⁻⁹ objects/km³)');ax.legend();save(fig,'30_held_out_comparison')
    (out/'summary.txt').write_text('Historical digitized >=10 cm reference only. Fold 0 is full-data descriptive fit; folds 1–4 are held-out. Grid samples anchor-defined region, not exhaustive Pareto front. Equal normalized ideal-distance compromise chosen on training data only.\n'+m.to_string(index=False)+'\n')
    print(m.to_string(index=False))
if __name__=='__main__':run()
