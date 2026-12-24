import re, sys, hashlib
from pathlib import Path
import numpy as np
import pymupdf as pdf

def extract(path):
    doc=pdf.open(path)
    page,=[p for p in doc if 'LCB v5 Accuracy' in p.get_text()]
    print('PDF',hashlib.sha256(Path(path).read_bytes()).hexdigest(),'page',page.number+1)
    streams=[doc.xref_stream(i).decode('latin1') for i,*_ in page.get_xobjects()]
    s,=[t for t in streams if '66.3 61.3 786.9 496.9 re W' in t]
    curves={}
    for m in re.finditer(r'(?m)^([\d.]+ [\d.]+ m\s+(?:[\d.]+ [\d.]+ l\s+){66})',s):
        rgb=re.findall(r'([\d.]+)\s+([\d.]+)\s+([\d.]+) RG',s[:m.start()])[-1]
        color=['orange','green','blue'][np.argmax(list(map(float,rgb)))]
        x,y=np.array([line.split()[:2] for line in m[1].strip().splitlines()],float).T
        if color in curves or max(abs(x-66.3-786.9*np.arange(67)/70))>1e-6:
            raise ValueError('Unexpected curve geometry')
        curves[color]=y
    return np.array([curves[k] for k in ('blue','green','orange')])

paths=[arg for arg in sys.argv[1:] if arg!='--export']
if not paths:
    raise SystemExit('Usage: python verify.py conference.pdf [arxiv.pdf] [--export]')
raw=extract(paths[0])
for other in paths[1:]:
    np.testing.assert_array_equal(raw,extract(other))
b,g,o=68+8*(raw-61.3)/496.9
n=279*8
grid=(100*np.arange(n+1)/n).astype('float32').astype(float)
# Integer arithmetic for rounding to hundredths of a percentage point.
allowed=set((10000*i+n//2)//n for i in range(n+1))
def err(v):
    return abs(v-grid[np.rint(v*n/100).astype(int)])
def reachable(v):
    return np.array([round(x*100) in allowed for x in v])
def digits(v):
    a=np.bincount(np.rint(v*100).astype(int)%10,minlength=10)
    return a, np.sum((a-len(v)/10)**2/(len(v)/10))
def stats(v):
    return v.mean(),v.std(ddof=1),np.ptp(v),np.corrcoef(v[:-1],v[1:])[0,1]
eps=1e-7
offsets=np.arange(-4,5)
loss=err(b[1:28,None]+offsets)
print('offset, hits',list(zip(offsets.tolist(),(loss<eps).sum(axis=0).tolist())))
shift=offsets[loss.argmin(axis=1)]
r=b[1:28]+shift
print('step, candidate offset',list(zip(range(2,56,2),shift.tolist())))
series=[o[1:],b[1:28],r,b[28:],g[1:43],g[43:]]
for name,v in zip(['orange','blue early','blue candidate','blue late','green early','green late'],series):
    e=err(v)
    print(name,len(v),'hits',int(sum(e<eps)),'min/mean/max',e.min(),e.mean(),e.max(),'two-decimal coordinates',int(sum(v==v.round(2))),'unreachable after rounding',int(sum(~reachable(v))))
for v in [b[1:28],r]:
    print('above green/orange',int(sum(v>g[1:28])),int(sum(v>o[1:28])),'means',v.mean(),g[1:28].mean(),o[1:28].mean())
t=np.r_[b[28:],g[43:]]
for v in [t,o[1:],np.r_[o[1:],g[1:43]]]:
    print('digits / chi-square',len(v),digits(v))
for x in [71.02,71.22]:
    print(x,[(name,(np.where(v==x)[0]*2+start).tolist()) for name,v,start in [('blue',b[28:],56),('green',g[43:],86)]])
for v in [b[1:28],b[28:],g[1:43],g[43:],o[1:28],o[28:]]:
    print('mean, sample sd, range, lag one Pearson',*[round(float(x),5) for x in stats(v)])

# Optional machine-readable export and diagnostic plot.
if '--export' in sys.argv:
    import csv
    with open('points.csv','w',encoding='utf-8',newline='') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(['color','temperature','step','pdf_y','accuracy_pct','nearest_n',
                    'abs_error_pp','direct_match','reachable_2dp','candidate_shift_pp'])
        for name,temp,y,v in zip(['blue','green','orange'],[0.6,0.8,1.0],raw,[b,g,o]):
            for i,z in enumerate(v):
                w.writerow([name,temp,2*i,f'{y[i]:.6f}',f'{z:.10f}',round(z*n/100),
                            f'{err(z):.10g}',int(err(z)<eps),int(round(z*100) in allowed),
                            shift[i-1] if name=='blue' and 1<=i<=len(shift) else ''])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,(ax,ax2)=plt.subplots(2,1,figsize=(10,6),height_ratios=[2,1],layout='constrained')
    blue,green,orange='#2460bd','#00835f','#cc650b'
    for a in (ax,ax2):
        a.spines[['top','right']].set_visible(False)
        a.grid(axis='y',color='#e2e7ef')
        a.set_axisbelow(True)
    steps=np.arange(2,56,2)
    for z,label,col,style in [(o[1:28],'T=1.0',orange,'-'),(g[1:28],'T=0.8',green,'-'),
                             (b[1:28],'T=0.6',blue,'-'),(r,'T=0.6 + candidate offsets',blue,'--')]:
        ax.plot(steps,z,style,color=col,label=label,lw=1.8)
    ax.set(title='A   |   Reported accuracy and candidate shifts (steps 2–54)',ylabel='Accuracy (%)',xticks=steps[::2])
    ax.legend(ncol=4,loc='upper center',frameon=False)
    ax.set_ylim(69.9,75.9)
    for row,v,start in [(1,b[28:],56),(0,g[43:],86)]:
        ax2.scatter(start+2*np.arange(len(v)),[row]*len(v),s=62,
                    c=np.where(reachable(v),'#95a8bb','#be3848'))
    ax2.set(title='B   |   Two-decimal scores: red = unreachable, grey = reachable after rounding',
            xlabel='Training step',yticks=[0,1],yticklabels=['T=0.8','T=0.6'],ylim=(-.65,1.65),xticks=np.arange(56,133,4))
    fig.savefig('checks.png',dpi=140)
