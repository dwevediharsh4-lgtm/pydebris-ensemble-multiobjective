"""Digitize published Fig. 5–7 from the original SDEEM PDF (not raw model outputs)."""
import argparse
from pathlib import Path
import fitz
import numpy as np
import pandas as pd
from PIL import Image
ROOT=Path(__file__).resolve().parent

def extract(pdf):
    with fitz.open(pdf) as doc:
        pix=doc[4].get_pixmap(matrix=fitz.Matrix(4,4),alpha=False)
        im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples).resize((2048,2894))
    a=np.asarray(im).astype(float); r,g,b=a.transpose(2,0,1)
    masks={'SDEEM2015':(b-r>35)&(g-r>15)&(b>g+15), 'ORDEM2000':(r-g>45)&(r-b>55), 'MASTER2009':(g-r>25)&(g-b>12), 'TLE':(r-g>25)&(b-g>30)&(b>r)}
    configs=[(100,359,744,185,468,0,8e-8,False,(585,194,737,252)),(10,367,706,586,855,0,1e-6,False,(603,591,705,638)),(1,358,737,957,1257,-7,-2,True,(608,1182,725,1233))]
    rows=[]
    for size,x0,x1,y0,y1,lo,hi,log,legend in configs:
        for model,mask in masks.items():
            if model=='TLE' and size!=100: continue
            m=mask.copy(); lx,ly,rx,ry=legend; m[2*ly:2*ry+1,2*lx:2*rx+1]=False
            for h in np.arange(225,2000,50):
                x=2*(x0+(x1-x0)*(h-200)/1800); c=int(round(x)); yy,xx=np.where(m[2*y0:2*y1+1,c-2:c+3]);
                if len(yy):
                    y=np.median(yy)/2+y0; v=lo+(hi-lo)*(y1-y)/(y1-y0); v=10**v if log else max(0,v)
                else: v=np.nan
                rows.append((size,h,model,v,'digitized' if np.isfinite(v) else 'missing'))
    return pd.DataFrame(rows,columns=['threshold_mm','altitude_km','model','density_km3','status'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('pdf');args=p.parse_args(); d=extract(args.pdf);d.to_csv(ROOT/'data/published_curves.csv',index=False);print(d.groupby(['threshold_mm','model']).density_km3.count())
