"""Convex identification of a forced mechanical system with a shared energy dictionary."""
from itertools import combinations
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import lsq_linear


class EnergyModel:
    """R denotes a periodic angular coordinate, P a translational coordinate.

    Public dynamics functions accept arrays of shape (batch, dof). Force inputs
    are generalized forces in the same coordinates as q.
    """
    def __init__(self, joints, floor=.01):
        if not joints or set(joints)-set('RP') or floor <= 0:
            raise ValueError("Expected joint string over R,P and positive inertia floor")
        self.joints, self.floor = joints, floor
        self.d = len(joints)
        eye = np.eye(self.d)
        rot = [eye[i] for i, j in enumerate(joints) if j == 'R']
        trans = [eye[i] for i, j in enumerate(joints) if j == 'P']
        # Include cumulative angles for a relative-angle serial chain.
        for i in range(2, len(rot)+1):
            rot.append(sum(rot[:i]))
        self.rot = np.array(rot).reshape(-1,self.d)
        self.trans = np.array(trans).reshape(-1,self.d)
        self.axis = np.vstack((self.rot, self.trans))
        self.curved = np.arange(len(self.axis)) < len(rot)
        pairs = list(combinations(range(len(self.axis)), 2))
        self.first = np.array(list(range(len(self.axis)))+[i for i,j in pairs for _ in range(2)])
        self.second = np.array(list(range(len(self.axis)))+[j for i,j in pairs for _ in range(2)])
        self.sign = np.array([0.]*len(self.axis)+[s for pair in pairs for s in (1.,-1.)])
        self.spring = np.array(trans+[a-b for a,b in combinations(trans,2)]).reshape(-1,self.d)
        self.drag = np.vstack((eye, [eye[i]-eye[i+1] for i in range(self.d-1)])) if self.d>1 else eye
        self.nk = len(self.first)
        self.npot = 2*(len(self.rot)+len(self.spring))
        self.size = self.nk+self.npot+2*len(self.drag)
        self.coef = np.zeros(self.size)

    def _geometry(self, q, v):
        phase = q @ self.axis.T
        c = np.where(self.curved, np.cos(phase), 1.)
        s = np.where(self.curved, np.sin(phase), 0.)
        tangent = np.stack((c,s), axis=-1)
        normal = np.stack((-s,c*self.curved), axis=-1)
        rate = v @ self.axis.T
        return tangent, normal, rate

    def _mix(self, value):
        s = self.sign.reshape((1,-1)+(1,)*(value.ndim-2))
        return value[:,self.first]+s*value[:,self.second]

    def _jac(self, tangent):
        return self._mix(tangent[:,:,:,None]*self.axis[None,:,None,:])

    def _potential(self,q):
        r, x = q@self.rot.T, q@self.spring.T
        val = np.column_stack((np.sin(r),np.cos(r),x*x/2,x**4/4))
        grad = np.concatenate([f[:,:,None]*axis for f,axis in
                               [(np.cos(r),self.rot),(-np.sin(r),self.rot),
                                (x,self.spring),(x**3,self.spring)]],axis=1)
        return val,grad

    def _drag(self,v):
        z = v@self.drag.T
        return np.concatenate((z[:,:,None]*self.drag,np.tanh(3*z)[:,:,None]*self.drag),axis=1)

    def _feature(self,kin,q,v):
        return np.concatenate((kin,self._potential(q)[1],self._drag(v)),axis=1).transpose(0,2,1)

    def _snapshot(self,q,v,a):
        t,n,r = self._geometry(q,v)
        j = self._jac(t)
        point_accel = self._mix(t*(a@self.axis.T)[:,:,None]+n*r[:,:,None]**2)
        kin = np.einsum('nked,nke->nkd',j,point_accel)
        return self._feature(kin,q,v)

    def _segment(self,q,v):
        t,n,r = self._geometry(q,v)
        speed = self._mix(t*r[:,:,None])
        momentum = np.einsum('nked,nke->nkd',self._jac(t),speed)
        curvature = self._jac(n*r[:,:,None])
        kinetic_grad = np.einsum('nked,nke->nkd',curvature,speed)
        return momentum, self._feature(-kinetic_grad,q,v)

    def _window_features(self,l,m,r,dt):
        vl,vr = (m-l)/dt,(r-m)/dt
        pl,fl = self._segment((l+m)/2,vl)
        pr,fr = self._segment((r+m)/2,vr)
        design = (fl+fr)/2
        design[:,:,:self.nk] += ((pr-pl)/dt).transpose(0,2,1)
        return design,(vr-vl)/dt

    def window_force(self,l,m,r,dt):
        if dt<=0:
            raise ValueError("Positive dt required")
        design,accel = self._window_features(l,m,r,dt)
        return self.floor*accel+design@self.coef

    def fit(self, snapshots=None, windows=None, ridge=1e-5, paired_inertia=True):
        """snapshots=(q,v,a,force); windows=(q_prev,q,q_next,dt,force).

        Window targets are means of external forces on adjacent half-steps.
        Supply unwrapped positions and uniform positive dt. Each supplied
        observation family receives equal total weight per force component.
        """
        if ridge<=0 or (snapshots is None and windows is None):
            raise ValueError("Provide observations and positive ridge")
        gram = np.zeros((self.size,self.size))
        rhs = np.zeros(self.size)
        for kind,data in [('snapshot',snapshots),('window',windows)]:
            if data is None:
                continue
            x,y,z = [np.asarray(i,dtype=float) for i in data[:3]]
            force = np.asarray(data[-1],dtype=float)
            if x.ndim!=2 or not len(x) or x.shape[1]!=self.d or any(a.shape!=x.shape for a in (y,z,force)):
                raise ValueError("Expected aligned nonempty (batch, dof) arrays")
            if kind=='window' and not float(data[3])>0:
                raise ValueError("Positive dt required")
            for start in range(0,len(x),128):
                sl = slice(start,start+128)
                l,m,r = x[sl],y[sl],z[sl]
                if kind=='snapshot':
                    design = self._snapshot(l,m,r)
                    accel = r
                else:
                    dt = float(data[3])
                    design,accel = self._window_features(l,m,r,dt)
                matrix = design.reshape(-1,self.size)
                target = (force[sl]-self.floor*accel).ravel()
                gram += (matrix.T@matrix)/len(x)
                rhs += (matrix.T@target)/len(x)
        gram.flat[::self.size+1] += ridge
        active = np.ones(self.size,dtype=bool)
        if not paired_inertia:
            active[len(self.axis):self.nk] = False
        upper = cholesky(gram[np.ix_(active,active)],lower=False)
        target = solve_triangular(upper.T,rhs[active],lower=True)
        lb = np.zeros(self.size)
        lb[self.nk:self.nk+2*len(self.rot)] = -np.inf
        solution = lsq_linear(upper,target,bounds=(lb[active],np.inf),method='bvls',tol=1e-10)
        if not solution.success:
            raise RuntimeError(solution.message)
        self.coef = np.zeros(self.size)
        self.coef[active] = solution.x
        return self

    def mass(self,q):
        t,_,_ = self._geometry(q,np.zeros_like(q))
        j = self._jac(t)
        return self.floor*np.eye(self.d)+np.einsum('nked,nkef,k->ndf',j,j,self.coef[:self.nk], optimize=True)

    def inverse(self,q,v,a):
        return self.floor*a+self._snapshot(q,v,a)@self.coef

    def forward(self,q,v,force):
        bias = self.inverse(q,v,np.zeros_like(v))
        return np.linalg.solve(self.mass(q),(force-bias)[:,:,None])[:,:,0]

    def energy(self,q,v):
        potential = self._potential(q)[0]@self.coef[self.nk:self.nk+self.npot]
        return potential+.5*np.einsum('ni,nij,nj->n',v,self.mass(q),v)

    def dissipated_power(self,v):
        drag = np.einsum('nkd,k->nd',self._drag(v),self.coef[self.nk+self.npot:])
        return np.sum(v*drag,axis=1)

    def save(self,path):
        np.savez_compressed(path,version=1,joints=self.joints,floor=self.floor,coef=self.coef)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            if int(data['version'])!=1:
                raise ValueError("Unsupported model version")
            model = cls(str(data['joints']),float(data['floor']))
            model.coef = data['coef']
        return model
