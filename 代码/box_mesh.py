"""Triangulation of axis-aligned box unions shared by plan execution and test fixtures."""
from itertools import product

import numpy as np


def solid(boxes):
    """Boundary triangles of the union of axis-aligned boxes, with shared walls removed."""
    cuts=[sorted({b[k][d] for b in boxes for k in (0,1)}) for d in range(3)]
    occupied=set()
    for index in product(*(range(len(c)-1) for c in cuts)):
        mid=[(cuts[d][i]+cuts[d][i+1])/2 for d,i in enumerate(index)]
        if any(all(lo[d]<v<hi[d] for d,v in enumerate(mid)) for lo,hi in boxes):
            occupied.add(index)
    triangles=[]
    for index in sorted(occupied):
        for axis in range(3):
            for sign in (-1,1):
                neighbor=list(index);neighbor[axis]+=sign
                if tuple(neighbor) in occupied:
                    continue
                face=[]
                for u,v in ((0,0),(1,0),(1,1),(0,1)):
                    c=list(index);c[axis]+=int(sign>0)
                    c[(axis+1)%3]+=u;c[(axis+2)%3]+=v
                    x,y,z=(cuts[d][i] for d,i in enumerate(c))
                    face.append([x,z,-y])  # Room X/Y/Z to glTF X/Y/Z.
                if sign<0:
                    face.reverse()
                a,b,c,d=face
                triangles.extend(([a,b,c],[a,c,d]))
    return np.asarray(triangles,dtype=float)
