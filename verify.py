"""Independent numerical checks of model identities, serialization and midpoint signs."""
import json
import numpy as np
from benchmark import OUT
from assembly import SpringAssembly
from energy_model import EnergyModel


def verify():
    rng = np.random.default_rng(113)
    models = {name:EnergyModel.load(OUT/(name+'.npz')) for name in ['arm','cartpole','chain','sarcos']}
    models['assembly'] = SpringAssembly(models['cartpole'],models['chain'],[1,0,-1,0,0],2.5,.3)
    records = {}
    for name,model in models.items():
        q,v,a = [rng.normal(0,.5,(32,model.d)) for _ in range(3)]
        force = model.inverse(q,v,a)
        h = 1e-5
        derivative = (model.energy(q+h*v,v+h*a)-model.energy(q-h*v,v-h*a))/(2*h)
        power = np.sum(force*v,axis=1)-model.dissipated_power(v)
        rec = dict(roundtrip=float(abs(model.forward(q,v,force)-a).max()),
                   power_error=float(abs(derivative-power).max()),
                   min_dissipation=float(model.dissipated_power(v).min()))
        assert rec['roundtrip']<1e-6 and rec['power_error']<1e-6 and rec['min_dissipation']>=-1e-10
        if isinstance(model,EnergyModel):
            rec['min_inertia_eigenvalue'] = float(np.linalg.eigvalsh(model.mass(q)).min())
            assert rec['min_inertia_eigenvalue']>=model.floor-1e-9
            shifted = q + (np.array(list(model.joints))=='R')*2*np.pi
            assert np.allclose(model.inverse(shifted,v,a),force)
            # Constant acceleration over two segments, refine dt and recover inverse force.
            def defect(dt):
                l,r = q-dt*v+.5*dt**2*a,q+dt*v+.5*dt**2*a
                pl,fl = model._segment((l+q)/2,(q-l)/dt)
                pr,fr = model._segment((r+q)/2,(r-q)/dt)
                design = (fl+fr)/2
                design[:,:,:model.nk] += ((pr-pl)/dt).transpose(0,2,1)
                return np.max(abs(model.floor*a+design@model.coef-force))
            rec['midpoint_error_dt_0.01'] = float(defect(.01))
            assert defect(.005) < .35*defect(.01)+1e-8
        records[name]=rec
    (OUT/'checks.json').write_text(json.dumps(records,indent=2))
    print('Passed power, roundtrip, inertia, periodicity and midpoint checks.')


if __name__=='__main__':
    verify()
