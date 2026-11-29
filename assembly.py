"""Compose fitted components with a known linear spring and viscous port."""
import numpy as np
from scipy.optimize import nnls


class SpringAssembly:
    def __init__(self, left, right, direction, stiffness, damping, rest=0.):
        self.left, self.right = left,right
        self.d = left.d+right.d
        self.g = np.asarray(direction,dtype=float)
        if self.g.shape!=(self.d,) or min(stiffness,damping)<0:
            raise ValueError("Expected one port direction and nonnegative coefficients")
        self.k,self.c,self.rest = stiffness,damping,rest

    def _parts(self, value):
        return value[:,:self.left.d],value[:,self.left.d:]

    @classmethod
    def identify_link(cls,left,right,candidates,window):
        """Select a single zero-rest-length connector, keeping both bodies frozen."""
        l,m,r,dt,force = window
        d = left.d
        internal = np.column_stack((left.window_force(l[:,:d],m[:,:d],r[:,:d],dt),
                                    right.window_force(l[:,d:],m[:,d:],r[:,d:],dt)))
        target = (force-internal).ravel()
        midpoint = (l+2*m+r)/4
        velocity = (r-l)/(2*dt)
        best,error = None,np.inf
        for direction in candidates:
            g = np.asarray(direction,dtype=float)
            columns = np.column_stack([((x@g)[:,None]*g).ravel() for x in (midpoint,velocity)])
            coef,residual = nnls(columns,target)
            if residual < error:
                best,error = cls(left,right,g,*coef),residual
        if best is None:
            raise ValueError("At least one candidate connector is required")
        return best

    def port(self,q,v):
        effort = self.k*(q@self.g-self.rest)+self.c*(v@self.g)
        return effort[:,None]*self.g

    def forward(self,q,v,force):
        lq,rq = self._parts(q)
        lv,rv = self._parts(v)
        lf,rf = self._parts(force-self.port(q,v))
        return np.column_stack((self.left.forward(lq,lv,lf),self.right.forward(rq,rv,rf)))

    def inverse(self,q,v,a):
        lq,rq = self._parts(q)
        lv,rv = self._parts(v)
        la,ra = self._parts(a)
        return np.column_stack((self.left.inverse(lq,lv,la),self.right.inverse(rq,rv,ra)))+self.port(q,v)

    def energy(self,q,v):
        lq,rq = self._parts(q)
        lv,rv = self._parts(v)
        return self.left.energy(lq,lv)+self.right.energy(rq,rv)+.5*self.k*(q@self.g-self.rest)**2

    def dissipated_power(self,v):
        lv,rv = self._parts(v)
        return self.left.dissipated_power(lv)+self.right.dissipated_power(rv)+self.c*(v@self.g)**2
