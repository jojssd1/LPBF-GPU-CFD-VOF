"""Numerical contracts of the resident single-phase transport and optics."""
from types import SimpleNamespace

import numpy as np
import pytest

from test_single_phase_void import gpu, single, device


@pytest.mark.parametrize("fraction", [.04, .96])
def test_dual_outflow_budget(gpu, fraction):
    from lpbf_ops.void_transport import limit_flux, wy_update
    wp = gpu
    minority = fraction < .5
    field = np.array([fraction]*3)
    phi = device(wp, field)
    ref = device(wp, field > .5)
    c = np.array([0., -.12, .08, 0.])
    flux = device(wp, c if minority else np.zeros_like(c))
    out = wp.zeros_like(phi)
    speed = device(wp, c)
    wp.launch(limit_flux, 3, inputs=[phi,speed,flux,0,1,1], device="cuda")
    wp.launch(wy_update, 3, inputs=[phi,flux,speed,ref,out,0,1,1], device="cuda")
    f = flux.numpy()
    np.testing.assert_allclose(f, c*(.2 if minority else .8), atol=1.e-15)
    np.testing.assert_allclose(out.numpy(), field-np.diff(f)+ref.numpy()*np.diff(c), atol=1.e-15)
    assert 0 <= out.numpy().min() <= out.numpy().max() <= 1
    assert out.numpy().sum() == pytest.approx(field.sum(), abs=1.e-15)


@pytest.mark.parametrize("order", [(0,1,2), (2,0,1), (1,2,0)])
def test_mac_nonuniform_momentum(gpu, order):
    from lpbf_ops.void_transport import advect_mac
    wp = gpu
    rng = np.random.default_rng(19)
    shape = (9,8,7)
    p = rng.uniform(.2,.8,shape)
    fs = [np.zeros(np.array(shape)+e) for e in np.eye(3,dtype=int)]
    vs = [rng.normal(size=f.shape) for f in fs]
    for f in fs:
        f[2:-2,2:-2,2:-2] = rng.uniform(-.02,.02,f[2:-2,2:-2,2:-2].shape)
    for d,v in enumerate(vs):
        np.moveaxis(v,d,0)[[0,-1]] = 0.
    def momentum(mass,vel):
        result = []
        for d,v in enumerate(vel):
            face = np.moveaxis(v,d,0)
            result.append(np.sum(np.moveaxis(mass,d,0)*.5*(face[:-1]+face[1:])))
        return np.array(result)
    initial = momentum(p,vs)
    u = [device(wp,v) for v in vs]
    m = device(wp,p)
    advect_mac(u,m,wp.empty_like(max(u,key=lambda x:x.size)),[device(wp,f) for f in fs],order,shape)
    mass = m.numpy().reshape(shape)
    np.testing.assert_allclose(mass, p-sum(np.diff(f,axis=d) for d,f in enumerate(fs)), atol=1.e-15)
    result = [a.numpy().reshape(v.shape) for a,v in zip(u,vs)]
    np.testing.assert_allclose(momentum(mass,result),initial,rtol=0,atol=2.e-14)
    assert all(np.max(abs(a-v)) > 1.e-3 for a,v in zip(result,vs))


def stress(wp,p,T,h=3.e-6):
    from lpbf_ops.void_stress import marangoni
    from lpbf_ops.vof_warp import void_plic_planes, void_surface_density
    phi = device(wp,p)
    grid = (*p.shape,h,h,h)
    planes = void_plic_planes(phi,*grid,False)
    area = void_surface_density(phi,planes,wp.zeros_like(phi),*grid)
    u = [device(wp,np.zeros(np.array(p.shape)+e)) for e in np.eye(3,dtype=int)]
    state = SimpleNamespace(phi=phi,fl=device(wp,np.ones_like(p)),T=device(wp,T),
        shape=p.shape,dx=h,dy=h,dz=h,nc=p.size,void_thr=.05,
        flow_cfg=SimpleNamespace(dgamma_dT=-2.6e-4),ux=u[0],uy=u[1],uz=u[2])
    return [a.numpy().reshape(np.array(p.shape)+e) for a,e in
            zip(marangoni(state,planes,area,False),np.eye(3,dtype=int))]


@pytest.mark.parametrize("fraction",[0.,.03,.049,.05,.5,1.])
def test_flat_shear(gpu,fraction):
    p = np.zeros((9,8,7))
    p[:,:,:3] = 1
    p[:,:,3] = fraction
    T = np.where(p>0, 2400.+30.*np.indices(p.shape)[0], 300.)
    x,y,z = stress(gpu,p,T)
    np.testing.assert_allclose(x[1:-1].sum(axis=2)*3.e-6,-2600.,atol=1.e-8)
    assert abs(y).max()+abs(z).max() < 1.e-5


def test_inclined_void_invariance(gpu):
    i,j,k = np.indices((9,8,9))
    p = np.clip(2.1+.5*i-k,0.,1.)
    for T in [2400., 2400.+i*8.+j*2.]:
        a = stress(gpu,p,np.where(p>0,T,300.))
        b = stress(gpu,p,np.where(p>0,T,5000.))
        for x,y in zip(a,b):
            np.testing.assert_allclose(x,y,atol=1.e-6)
            if np.ndim(T)==0:
                assert np.max(abs(x)) == 0.


def test_drude_reference_and_validation():
    from lpbf_ops.drude import Drude, read_drude
    from lpbf_ops.optical import fresnel_normal
    d = read_drude({"optical_model":"drude"},{"drude":dict(electron_density_m3=1.11e30,
                                                             resistivity_ohm_m=1.9e-6)})
    assert fresnel_normal(*d.nk(1070.)) == pytest.approx(.38249725476,abs=2.e-9)
    assert d.nk(532.) != d.nk(1070.)
    assert read_drude({}, {}) is None
    for density,rho in [(0.,1.), (1.,-1.),(1.,None),(1.,np.nan)]:
        with pytest.raises(ValueError):
            Drude(density,rho)
    with pytest.raises(ValueError):
        Drude(1.e30,None,[(1000.,1.e-6),(900.,2.e-6)])


@pytest.mark.parametrize("precision",["fp32","fp64"])
@pytest.mark.parametrize("temperature",[None,300.,2300.,4150.,5500.])
def test_drude_gpu(gpu,monkeypatch,temperature,precision):
    from lpbf_ops.drude import Drude
    from lpbf_ops.optical import fresnel_normal
    from lpbf_ops.raytrace_laser import RayTraceLaserParameters
    from lpbf_ops.warp_kernels import trace_keyhole_rays_device
    monkeypatch.setenv("LPBF_PLUME_ATTEN_M","0")
    monkeypatch.setenv("LPBF_OPT_TEMP_DRUDE","1")
    model = Drude(1.11e30,1.9e-6) if temperature is None else Drude(1.11e30,None,
        [(1000.,1.e-6),(3000.,2.e-6),(5000.,2.5e-6)])
    h = 3.e-6
    p = np.zeros((12,12,8))
    p[:,:,:4] = 1
    phi = device(gpu,p)
    q = gpu.zeros_like(phi)
    T = None if temperature is None else device(gpu,np.full_like(p,temperature))
    laser = RayTraceLaserParameters(1.,2*h,drude=model,wavelength_nm=1070.)
    info = trace_keyhole_rays_device(phi,None,q,*p.shape,h,h,h,6*h,6*h,laser,
                                      precision=precision,temp_1d_w=T)
    tol = 3.e-6 if precision=="fp32" else 3.e-13
    assert info["energy_balance_error_W"] < tol
    assert info["effective_absorptivity"] == pytest.approx(
        fresnel_normal(*model.nk(1070.,temperature)),abs=tol)


def test_volume_budget(gpu):
    from lpbf_ops.vof_warp import plic_flux_step_device
    from lpbf_ops.void_transport import volume_budget
    wp = gpu
    p = np.full((5,6,7),.5)
    vel = [np.zeros(np.array(p.shape)+e) for e in np.eye(3,dtype=int)]
    vel[0][2,2,2] = .21
    vel[1][2,3,2] = -.2
    vel[2][2,2,2] = .1
    u = [device(wp,v) for v in vel]
    out = device(wp,p)
    wp.launch(volume_budget,dim=p.size,inputs=[*u,out,wp.vec3d(1.,1.,1.),6,7,0],device="cuda")
    assert out.numpy().max() == pytest.approx(.51)
    with pytest.raises(ValueError, match="budget"):
        plic_flux_step_device(device(wp,p),out,u,[wp.zeros_like(v) for v in u],
                              1.,1.,1.,1.,*p.shape,void_threshold=.05)


def test_no_evap_still_has_surface(gpu):
    from dataclasses import replace
    from test_single_phase_void import build_state
    state = build_state(hot=True)
    state.flow_cfg = replace(state.flow_cfg,enable_evaporation=False,enable_recoil=False)
    diag = state.step(2.e-8,need_full_diag=True)
    assert diag["marangoni_force_max_N_m3"] > 0
    assert diag["momentum_substeps"] == diag["vof_substeps"]
    assert diag["div_linf"] < 1.e-5
    assert diag["evaporative_cooling_W"] == 0.
    assert state._void_area.numpy().max() > 0
