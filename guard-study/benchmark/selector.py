"""Geometry-only cohort. Selection uses no CT values, scores, or fitted paths."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

HERE = Path(__file__).resolve().parent
if __package__:
    from . import choose, switch1447
else:
    sys.path.insert(0, str(HERE.parents[2]/'publish-stage'/'sheet-continuation'))
    from benchmark import choose, switch1447

SEED=928741

def select(root):
    prior = choose.select(root,seed=21707,excluded=switch1447.CASES,rounds=6)
    grids = {w:switch1447.read(root,w) for w in ['w058','w060','w062']}
    rng=np.random.default_rng(SEED)
    info={}
    candidates={}
    for pair in choose.PAIRS:
        g,t = [grids[k] for k in pair]
        ix,ij,d=choose.correspondence(g,t)
        # Exact 23 by 17 halo donor cells, including the high-index corner.
        a=minimum_filter(ij,size=(23,17,1))
        b=maximum_filter(ij,size=(23,17,1))+1
        dr,dc=np.gradient(g,axis=(0,1))
        n=np.cross(dc,dr)
        n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1.e-8)
        q=g+n*d[...,None]
        # Bound all 15 by 9 source and donor core vertices, with margin for
        # 78 voxel rays, trilinear sampling and small interpolation overshoot.
        lo=minimum_filter(np.minimum(g,q),size=(15,9,1))-90
        hi=maximum_filter(np.maximum(g,q),size=(15,9,1))+90
        info[pair]=a,b,lo,hi
        candidates[pair]=rng.permutation(ix)

    def box(k,j,r,c):
        a,b,lo,hi=info[k,j]
        return {k:(np.array([r-12,c-9]),np.array([r+12,c+9])),
                j:(a[r,c],b[r,c]),'xyz':(lo[r,c],hi[r,c])}

    def avoid(coords,k,j,used):
        a,b,lo,hi=info[k,j]
        r,c=coords.T
        bounds={k:(coords-[12,9],coords+[12,9]),j:(a[r,c],b[r,c]),'xyz':(lo[r,c],hi[r,c])}
        keep=np.ones(len(coords),bool)
        for old in used:
            for code,(l,h) in bounds.items():
                if code in old:
                    keep &= ((l>old[code][1])|(h<old[code][0])).any(1)
        return coords[keep]
    used=[box(*s) for s in list(switch1447.CASES)+prior]
    for k,j in choose.PAIRS:
        candidates[k,j]=avoid(candidates[k,j],k,j,used)
    result=[]
    for pair in choose.PAIRS*6:
        if not len(candidates[pair]):
            raise ValueError('Insufficient locations for this seed')
        r,c=map(int,candidates[pair][0])
        site=(*pair,r,c)
        result.append(site)
        print(site, flush=True)
        for k,j in choose.PAIRS:
            candidates[k,j]=avoid(candidates[k,j],k,j,[box(*site)])
    return result

if __name__=='__main__':
    sites=select(HERE.parent)
    (HERE/'sites.json').write_text(json.dumps(sites,indent=2))
