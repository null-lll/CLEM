"""Seven-axis inverse dynamics on held-out SARCOS pose cells."""
import hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits
from benchmark import KernelRegressor,OUT,write
from energy_model import EnergyModel


def main():
    source = Path(__file__).resolve().parent/'data'/'sarcos_inv.mat'
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if sha!='b8a249733253ba6097372fedee7696833fcf30de42037d5b4a7227f21a6d1d97':
        raise ValueError("Unexpected data hash")
    raw = loadmat(source)['sarcos_inv']
    q,v,a,f = np.hsplit(raw,4)
    _,groups = np.unique(np.floor(q[:,:3]/.25),axis=0,return_inverse=True)
    rows,splits = [],{}
    OUT.mkdir(exist_ok=True)
    for seed in [17,29,43]:
        pool,test = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(q,groups=groups))
        train = np.random.default_rng(seed).permutation(pool)[:1024]
        assert not set(groups[test]).intersection(groups[train])
        splits.update({f'train_{seed}':train,f'test_{seed}':test})
        model = EnergyModel('R'*7).fit((q[train],v[train],a[train],f[train]))
        rbf = KernelRegressor().fit(raw[train,:21],f[train])
        if seed==17:
            model.save(OUT/'sarcos.npz')
        for name,inv in [('energy',model.inverse),('rbf',rbf.predict)]:
            pred = np.vstack([inv(q[idx],v[idx],a[idx]) for idx in np.array_split(test,len(test)//128+1)])
            rmse = np.sqrt(np.mean((pred-f[test])**2,axis=0))
            norm = rmse/f[train].std(0)
            rows.append(dict(seed=seed,model=name,n_test=len(test),mean_joint_nrmse=norm.mean(),
                             **{f'joint_{j+1}_nrmse':val for j,val in enumerate(norm)}))
    write('sarcos.csv',rows)
    np.savez_compressed(OUT/'sarcos_splits.npz',**splits)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
