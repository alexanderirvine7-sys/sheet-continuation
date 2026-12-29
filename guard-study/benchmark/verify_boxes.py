"""Check CT separation from PHerc. 1447 meshes without accessing CT intensities.

The interval bounds cover every source/donor convex mixture per node,
including original grids, preexisting controls and tilted transitions.
"""
from pathlib import Path
import sys, json, argparse
from itertools import combinations
import numpy as np
from scipy.ndimage import map_coordinates
HERE=Path(__file__).resolve().parent
if __package__:
    from . import choose,switch1447
else:
    sys.path.insert(0,str(HERE.parents[2]/'publish-stage'/'sheet-continuation'))
    from benchmark import choose,switch1447

def cardinal(length,start,stop):
    coords=np.arange(8*start,8*stop+1)/8
    return np.column_stack([map_coordinates(e,[coords],order=3) for e in np.eye(length)])

# Separable cubic interpolation is linear. Propagate vertexwise interval
# half-widths through the absolute cardinal kernels to bound any mixture.
R,C=cardinal(23,4,18),cardinal(17,4,12)

def interp(p,absolute=False):
    a,b=(abs(R),abs(C)) if absolute else (R,C)
    return np.einsum('ia,abk,jb->ijk',a,p,b,optimize=True)

def bounds(mesh_dir,case):
    _,source,donor=switch1447.patch(mesh_dir,case=case)
    mid=interp((source+donor)*.5)
    extent=interp(abs(source-donor)*.5,True)
    # Every unit normal has absolute components <= 1. Expand for all
    # depths -78..78, then enclose both trilinear neighbors on every axis.
    low=np.floor(np.min(mid-extent,axis=(0,1))-78.000001).astype(int)
    high=np.ceil(np.max(mid+extent,axis=(0,1))+78.000001).astype(int)
    assert np.all(low>=0) and np.all(high<np.array(switch1447.SHAPE)[::-1])
    uv=np.mgrid[:113,:65]/8+4
    for q in (source,donor):
        full=np.stack([map_coordinates(z,uv,order=3) for z in q.transpose(2,0,1)],-1)
        assert np.max(np.abs(full-interp(q)))<1e-7
        assert np.all(full-78>=low) and np.all(full+78<=high)
    return np.array((low,high))

def separation(x,y):
    return np.maximum(np.maximum(x[0]-y[1], y[0]-x[1]),0)
def audit(mesh_dir,new,tilted):
    standard=list(map(tuple,switch1447.CASES[:12]))
    prior=standard+list(map(tuple,tilted))
    new=list(map(tuple,new))
    assert len(prior)==24 and len(set(prior+new))==len(prior)+len(new)
    dataset=prior+new
    regions=np.stack([bounds(mesh_dir,row) for row in dataset])
    pairs=[(i,j) for i,j in combinations(range(len(dataset)),2) if j>=len(prior)]
    tests=[]
    for i,j in pairs:
        d=separation(regions[i],regions[j])
        blocks=separation(regions[i]//128,regions[j]//128)
        tests.append(dict(i=i,j=j,separation_xyz=d.tolist(),
                          distance=float(np.linalg.norm(d)),shared_chunk_possible=not bool(blocks.any())))
    return dict(sites=[dict(case=c,group='standard' if i<12 else 'tilted' if i<24 else 'new',
                     enclosing_inclusive_xyz=b.tolist()) for i,(c,b) in enumerate(zip(dataset,regions))],
                pairs=len(tests),overlap=[t for t in tests if t["distance"]==0],
                closest=min(tests,key=lambda t:t['distance']),
                shared_chunk_possible=sum(t["shared_chunk_possible"] for t in tests),checks=tests)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('meshes',type=Path)
    p.add_argument('new',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    new=json.loads(a.new.read_text())
    tilted=choose.select(a.meshes,seed=21707,excluded=switch1447.CASES[:12],rounds=6)
    report=audit(a.meshes,new,tilted)
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k not in ('checks','sites')})
    assert not report['overlap']
