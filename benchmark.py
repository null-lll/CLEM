"""Train independent bodies, evaluate both directions and roll out a new assembly."""
import csv
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from energy_model import EnergyModel
from assembly import SpringAssembly

OUT = Path(__file__).resolve().parent/'results'
SYSTEMS = {'arm':'RR','cartpole':'PR','chain':'PPP'}
DT = .025


def plant(name,q,v,f):
    n,d = q.shape
    mass = np.zeros((n,d,d))
    if name=='arm':
        c,s = np.cos(q[:,1]),np.sin(q[:,1])
        mass[:,0,0],mass[:,1,1] = 2.4+c,.65
        mass[:,0,1] = mass[:,1,0] = .65+.5*c
        g = 2.8*np.sin(q.sum(axis=1))
        bias = np.column_stack((7*np.sin(q[:,0])+g-.5*s*v[:,1]*(2*v[:,0]+v[:,1]),
                                g+.5*s*v[:,0]**2))
    elif name=='cartpole':
        c,s = np.cos(q[:,1]),np.sin(q[:,1])
        mass[:,0,0],mass[:,1,1] = 1.55,.38
        mass[:,0,1] = mass[:,1,0] = .39*c
        bias = np.column_stack((-.39*s*v[:,1]**2,3.826*s))
    elif name=='chain':
        mass[:] = np.diag([1.3,.85,1.1])
        e = np.diff(q,axis=1)
        # Nonpolynomial elastic mismatch outside the model's quadratic/quartic basis.
        spring = 2*e+.4*e**3+.55*np.sin(2.2*e)
        bias = 1.3*q+.16*q**3
        bias[:,:-1] -= spring
        bias[:,1:] += spring
    else:
        raise ValueError(name)
    bias += .16*v+.1*np.tanh(3*v)+.025*v*np.abs(v)
    return np.linalg.solve(mass,(f-bias)[:,:,None])[:,:,0]


def drive(name,rng,n):
    d = len(SYSTEMS[name])
    freq = rng.uniform(.5,3,(n,d,2))
    phase = rng.uniform(-np.pi,np.pi,(n,d,2))
    amplitude = rng.uniform(.3,2,(n,d,2))
    if name=='cartpole':
        amplitude[:,1] = 0
    return lambda t: (amplitude*np.sin(freq*t+phase)).sum(axis=-1)


def trajectory(fn,q,v,control,steps,dt=DT):
    states = [np.column_stack((q,v))]
    def rate(x,t):
        q,v = np.hsplit(x,2)
        return np.column_stack((v,fn(q,v,control(t))))
    for i in range(steps):
        x,t = states[-1],i*dt
        k1 = rate(x,t)
        k2 = rate(x+dt*k1/2,t+dt/2)
        k3 = rate(x+dt*k2/2,t+dt/2)
        k4 = rate(x+dt*k3,t+dt)
        states.append(x+dt*(k1+2*k2+2*k3+k4)/6)
    return np.stack(states)


class KernelRegressor:
    def fit(self,x,y):
        self.mu,self.sd = x.mean(0),np.maximum(x.std(0),1e-6)
        self.x = (x-self.mu)/self.sd
        self.bias = y.mean(0)
        k = self.kernel(self.x)
        k.flat[::len(k)+1] += .003
        self.alpha = solve(k,y-self.bias,assume_a='pos')
        return self

    def kernel(self,z):
        return np.exp(-.5*cdist(z,self.x,'sqeuclidean')/z.shape[1])

    def predict(self,q,v,f):
        return self.kernel((np.column_stack((q,v,f))-self.mu)/self.sd)@self.alpha+self.bias


def metric(a,b):
    return np.sqrt(np.mean((a-b)**2))


def data(name,rng,count,extent):
    d = len(SYSTEMS[name])
    q,v,f = [rng.uniform(-extent*s,extent*s,(count,d)) for s in [1,1.5,4]]
    if name=='cartpole':
        f[:,1] = 0
    return q,v,plant(name,q,v,f),f


def train_body(name,seed,rows):
    rng = np.random.default_rng(seed)
    joints = SYSTEMS[name]
    d = len(joints)
    fn = lambda q,v,f: plant(name,q,v,f)
    q,v,a,f = data(name,rng,384,1.)
    snap = (q,v,a+rng.normal(0,.03,a.shape),f)
    qt,vt,_,_ = data(name,rng,12,1.)
    control = drive(name,rng,12)
    path = trajectory(fn,qt,vt,control,41)
    pos = path[:,:,:d]+rng.normal(0,2e-5,path[:,:,:d].shape)
    forces = [(control((i-.5)*DT)+control((i+.5)*DT))/2 for i in range(1,41)]
    flat = lambda arr: np.reshape(arr,(-1,d))
    l,m,r = [flat(x) for x in [pos[:-2],pos[1:-1],pos[2:]]]
    wf = flat(forces)
    win = (l,m,r,DT,wf)
    tq,tv,ta,tf = data(name,rng,512,1.6)
    startq,startv,_,_ = data(name,rng,8,1.3)
    law = drive(name,rng,8)
    truth = trajectory(fn,startq,startv,law,80)
    models = {}
    for mode in ['snapshots','positions','mixed','single_atoms','rbf']:
        if mode=='rbf':
            # Same 384 snapshots and 480 windows, central-difference pseudo-labels.
            q_all = np.vstack((q,m))
            v_all = np.vstack((v,(r-l)/(2*DT)))
            a_all = np.vstack((snap[2],(r-2*m+l)/DT**2))
            f_all = np.vstack((f,wf))
            fw = KernelRegressor().fit(np.column_stack((q_all,v_all,f_all)),a_all).predict
            inv = KernelRegressor().fit(np.column_stack((q_all,v_all,a_all)),f_all).predict
        else:
            model = EnergyModel(joints).fit(snap if mode!='positions' else None,
                                            win if mode!='snapshots' else None,
                                            paired_inertia=mode!='single_atoms')
            fw,inv = model.forward,model.inverse
            models[mode] = model
            if seed==17 and mode=='mixed':
                model.save(OUT/(name+'.npz'))
        pred = trajectory(fw,startq,startv,law,80)
        if not np.isfinite(pred).all():
            raise RuntimeError((mode,name,'nonfinite rollout'))
        rows.append(dict(system=name,seed=seed,model=mode,accel_rmse=metric(fw(tq,tv,tf),ta),
                         force_rmse=metric(inv(tq,tv,ta),tf),position_rmse=metric(pred[:,:,:d],truth[:,:,:d])))
    return models['mixed']


def coupled(cart,chain,seed,endpoint,k,c):
    rng = np.random.default_rng(seed+400)
    idx = endpoint+1
    direction = np.eye(5)[0]-np.eye(5)[idx]
    assembly = SpringAssembly(cart,chain,direction,k,c)
    unlinked = SpringAssembly(cart,chain,direction,0.,0.)
    def truth(q,v,f):
        f = f.copy()
        coupling = k*(q[:,0]-q[:,idx])+c*(v[:,0]-v[:,idx])
        f[:,0] -= coupling
        f[:,idx] += coupling
        return np.column_stack((plant('cartpole',q[:,:2],v[:,:2],f[:,:2]),
                                plant('chain',q[:,2:],v[:,2:],f[:,2:])))
    q,v = [rng.uniform(-1,1,(12,5)) for _ in range(2)]
    ca,ch = drive('cartpole',rng,12),drive('chain',rng,12)
    control = lambda t: np.column_stack((ca(t),ch(t)))
    actual = trajectory(truth,q,v,control,80)
    # One three-position window from each independent calibration trajectory.
    # The three candidates attach the cart to one of the three translating masses.
    qc,vc = [rng.uniform(-1,1,(12,5)) for _ in range(2)]
    cdrive,hdrive = drive('cartpole',rng,12),drive('chain',rng,12)
    cal_control = lambda t: np.column_stack((cdrive(t),hdrive(t)))
    cal = trajectory(truth,qc,vc,cal_control,2)[:,:,:5]
    cal += rng.normal(0,2e-5,cal.shape)
    cal_force = (cal_control(.5*DT)+cal_control(1.5*DT))/2
    candidates = [np.eye(5)[0]-np.eye(5)[j] for j in [4,3,2]]
    learned = SpringAssembly.identify_link(cart,chain,candidates,(*cal,DT,cal_force))
    records = []
    for name,model in [('connected',assembly),('identified',learned),('disconnected',unlinked)]:
        pred = trajectory(model.forward,q,v,control,80)
        records.append(dict(seed=seed,model=name,true_endpoint=endpoint,true_k=k,true_c=c,k=model.k,c=model.c,
                            attached_mass=int(np.argmin(model.g)-1) if name!='disconnected' else 0,
                            cart_x_rmse=metric(pred[:,:,0],actual[:,:,0]),
                            pole_angle_rmse=metric(pred[:,:,1],actual[:,:,1]),
                            chain_x_rmse=metric(pred[:,:,2:5],actual[:,:,2:5])))
        if seed==17 and name=='connected' and endpoint==1:
            np.savez_compressed(OUT/'assembly_rollout.npz',time=np.arange(81)*DT,
                                reference=actual[:,0],prediction=pred[:,0])
    return records


def write(filename,rows):
    with (OUT/filename).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    rows,connections = [],[]
    for seed in [17,29,43]:
        fitted = {name:train_body(name,seed,rows) for name in SYSTEMS}
        for endpoint,k,c in [(1,2.5,.3),(2,4.,.5),(3,1.5,.2)]:
            connections.extend(coupled(fitted['cartpole'],fitted['chain'],seed,endpoint,k,c))
        print('Completed seed',seed,flush=True)
    write('simulation.csv',rows)
    write('assembly.csv',connections)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
