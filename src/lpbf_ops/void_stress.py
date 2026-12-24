"""Single-phase PLIC stress quadrature and pressure jump."""
import warp as wp

from .vof_warp import _surface_parts
from .void_transport import sweep_faces


@wp.kernel
def _shear(p: wp.array(dtype=wp.float64), temp: wp.array(dtype=wp.float64),
           fl: wp.array(dtype=wp.float64), normal: wp.array(dtype=wp.float64),
           alpha: wp.array(dtype=wp.float64), area: wp.array(dtype=wp.float64),
           fx: wp.array(dtype=wp.float64), fy: wp.array(dtype=wp.float64),
           fz: wp.array(dtype=wp.float64), size: wp.vec3i, h: wp.vec3d,
           threshold: wp.float64, slope: wp.float64, mirror: int):
    q = wp.tid()
    zero = wp.float64(0.)
    half = wp.float64(.5)
    if area[q] <= zero or fl[q] <= half:
        return
    nx = size[0]
    ny = size[1]
    nz = size[2]
    strides = wp.vec3i(ny*nz,nz,1)
    grad = wp.vec3d(zero)
    owner = q
    # Centred with two metal neighbours, one-sided with one. Never
    # sample a pure void temperature, including across the symmetry plane.
    for d in range(3):
        s = strides[d]
        j = (q/s)%size[d]
        lo = q
        hi = q
        count = int(0)
        if j > 0:
            if p[q-s] > zero:
                lo = q-s
                count += 1
        elif d == 1 and mirror != 0:
            count += 1
        if j+1 < size[d]:
            if p[q+s] > zero:
                hi = q+s
                count += 1
        if count > 0:
            grad[d] = (temp[hi]-temp[lo])/(wp.float64(count)*h[d])
        # Thin surface slivers load the nearest active metal stencil.
        if p[q] < threshold:
            if p[lo] > p[owner]:
                owner = lo
            if p[hi] > p[owner]:
                owner = hi
    if p[owner] < threshold:
        return  # no resolved momentum DOF for an isolated subthreshold drop
    cut, exposed = _surface_parts(q,p,normal,alpha,nx,ny,nz,h[0],h[1],h[2])
    # Sum A*(I-n n^T) grad(T) over cut plane and exposed axis faces.
    # Opposite normals of an unresolved box must not cancel each other.
    shear = grad*area[q] - wp.cw_mul(exposed,grad)
    if wp.length(cut) > zero:
        shear -= cut*(wp.dot(cut,grad)/wp.length(cut))
    t = wp.clamp((fl[q]-half)/wp.float64(.1),zero,wp.float64(1.))
    gate = t*t*(wp.float64(3.)-wp.float64(2.)*t)
    shear *= half*slope*gate
    for d in range(3):
        faces = sweep_faces(owner,d,ny,nz)
        for side in range(2):
            if d == 0:
                wp.atomic_add(fx,faces[side],shear[d])
            elif d == 1:
                wp.atomic_add(fy,faces[side],shear[d])
            else:
                wp.atomic_add(fz,faces[side],shear[d])


def marangoni(state, planes, area, mirror):
    if not hasattr(state, "_shear_faces"):
        state._shear_faces = tuple(wp.zeros_like(u) for u in (state.ux,state.uy,state.uz))
    for f in state._shear_faces:
        f.zero_()
    wp.launch(_shear, dim=state.nc, inputs=[
        state.phi, state.T, state.fl, *planes, area, *state._shear_faces,
        wp.vec3i(*state.shape), wp.vec3d(state.dx,state.dy,state.dz),
        wp.float64(state.void_thr), wp.float64(state.flow_cfg.dgamma_dT), int(mirror)],
        device=state.phi.device)
    return state._shear_faces


@wp.kernel
def recoil_jump(left: wp.array(dtype=wp.int32), right: wp.array(dtype=wp.int32),
                p: wp.array(dtype=wp.float64), pressure: wp.array(dtype=wp.float64),
                area: wp.array(dtype=wp.float64), jump: wp.array(dtype=wp.float64),
                threshold: wp.float64):
    # Use the same discrete pressure gradient as capillarity. Sample
    # pressure from the actual surface, even on a subthreshold cut.
    f = wp.tid()
    l = left[f]
    r = right[f]
    a = p[l]
    b = p[r]
    z = wp.float64(0.)
    if a < threshold:
        a = z
    if b < threshold:
        b = z
    jump[f] = z
    if a != b:
        # Weight only active metal interface cells (p >= threshold) by their
        # PLIC surface area density so cold bulk metal (area == 0) does not
        # dilute the boiling surface recoil jump, while subthreshold slivers
        # (p < threshold) remain strictly excluded. Fallback to volume
        # fraction when neither side has a reconstructed PLIC cut.
        wl = z
        wr = z
        if a > z:
            wl = area[l]
        if b > z:
            wr = area[r]
        if wl + wr <= z:
            wl = a
            wr = b
        jump[f] = (b-a)*(pressure[l]*wl+pressure[r]*wr)/(wl+wr)
