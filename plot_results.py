import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from benchmark import OUT


def main():
    with np.load(OUT/'assembly_rollout.npz') as data:
        fig, axes = plt.subplots(3,1,figsize=(7,6),sharex=True,layout='constrained')
        for i,(ax,label) in enumerate(zip(axes,['Cart (m)','Pole (rad)','First mass (m)'])):
            ax.plot(data['time'],data['reference'][:,i],label='Reference',lw=2.8)
            ax.plot(data['time'],data['prediction'][:,i],'--',label='Composed model',lw=1.8)
            ax.set_ylabel(label)
        axes[0].legend()
        axes[-1].set_xlabel('Time (s)')
        fig.savefig(OUT/'assembly.png',dpi=160)
    with (OUT/'simulation.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig,axes = plt.subplots(1,3,figsize=(10,4),layout='constrained')
    for ax,system in zip(axes,['arm','cartpole','chain']):
        methods = ['mixed','positions','snapshots','single_atoms','rbf']
        groups = [[float(r['position_rmse']) for r in rows if r['system']==system and
                   r['model']==m] for m in methods]
        ax.bar(range(len(methods)),np.mean(groups,axis=1),color=['#137e76']+['#8094a3']*4)
        for i,values in enumerate(groups):
            ax.scatter(np.full(len(values),i),values,s=12,color='#283a45')
        ax.set_xticks(range(len(methods)),['Mixed','Window','Snapshot','Single','RBF'],rotation=40)
        ax.set(title=system,yscale='log')
    axes[0].set_ylabel('2 s position RMSE (log scale)')
    fig.savefig(OUT/'simulation.png',dpi=160)


if __name__=='__main__':
    main()
