"""Use the saved component models in a previously unseen assembly."""
import numpy as np
from energy_model import EnergyModel
from assembly import SpringAssembly
from benchmark import OUT,trajectory


def main():
    cart = EnergyModel.load(OUT/'cartpole.npz')
    chain = EnergyModel.load(OUT/'chain.npz')
    system = SpringAssembly(cart,chain,[1,0,-1,0,0],stiffness=2.5,damping=.3)
    q = np.array([[.8,.3,-.4,.1,.2]])
    v = np.zeros_like(q)
    zero_force = lambda time: np.zeros_like(q)
    prediction = trajectory(system.forward,q,v,zero_force,80)
    energy = system.energy(prediction[:,0,:5],prediction[:,0,5:])
    print('Initial q:',q[0])
    print('Predicted q after 2 s:',prediction[-1,0,:5].round(4))
    print('Mechanical energy at 0 and 2 s:',energy[[0,-1]].round(5))


if __name__=='__main__':
    main()
