"""Shared face flux budgets for resident single-phase transport."""
import warp as wp


@wp.func
def sweep_faces(q: int, axis: int, ny: int, nz: int):
    if axis == 0:
        return wp.vec2i(q, q+ny*nz)
    if axis == 1:
        y = q+(q/(ny*nz))*nz
        return wp.vec2i(y, y+nz)
    z = q+q/nz
    return wp.vec2i(z, z+1)


@wp.kernel
def volume_budget(ux: wp.array(dtype=wp.float64), uy: wp.array(dtype=wp.float64),
                  uz: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
                  scale: wp.vec3d, ny: int, nz: int, check_only: int):
    # Bound total inflow (WY minority) and outflow (flux-form MAC mass)
    # separately, instead of adding extrema at unrelated cells.
    q = wp.tid()
    y = q+(q/(ny*nz))*nz
    z = q+q/nz
    lo = wp.vec3d(ux[q],uy[y],uz[z])
    hi = wp.vec3d(ux[q+ny*nz],uy[y+nz],uz[z+1])
    incoming = wp.float64(0.)
    outgoing = wp.float64(0.)
    zero = wp.float64(0.)
    for d in range(3):
        incoming += scale[d]*(wp.max(lo[d],zero)+wp.max(-hi[d],zero))
        outgoing += scale[d]*(wp.max(-lo[d],zero)+wp.max(hi[d],zero))
    swept = wp.max(incoming,outgoing)
    if check_only != 0:
        if not wp.isfinite(swept) or swept > wp.float64(.5):
            wp.atomic_max(out,0,wp.float64(1.))
    else:
        out[q] = swept


@wp.kernel
def limit_flux(p: wp.array(dtype=wp.float64), c: wp.array(dtype=wp.float64),
               f: wp.array(dtype=wp.float64), axis: int, ny: int, nz: int):
    # Each face is read and written by its donor only. Budget BOTH metal
    # and void outflow, preserving the split of the limited constituent.
    q = wp.tid()
    pair = sweep_faces(q, axis, ny, nz)
    i = pair[0]
    j = pair[1]
    z = wp.float64(0.)
    one = wp.float64(1.)
    p_cl = wp.clamp(p[q], z, one)
    a = wp.max(-c[i], z)
    b = wp.max(c[j], z)
    x = wp.float64(0.)
    y = wp.float64(0.)
    if a > z:
        x = wp.clamp(-f[i], z, a)
    if b > z:
        y = wp.clamp(f[j], z, b)
    metal = x+y
    gas = (a-x)+(b-y)
    free = one-p_cl
    if metal > z:
        if metal > p_cl:
            x = x*(p_cl/metal)
            y = p_cl-x
    elif gas > z:
        if gas > free:
            g = (a-x)*(free/gas)
            x = a-g
            y = b-(free-g)
    if metal > z and metal <= p_cl:
        if gas > z:
            if gas > free:
                g = (a-x)*(free/gas)
                x = a-g
                y = b-(free-g)
    if a > z:
        f[i] = -wp.clamp(x, z, a)
    if b > z:
        f[j] = wp.clamp(y, z, b)


@wp.kernel
def wy_update(p: wp.array(dtype=wp.float64), f: wp.array(dtype=wp.float64),
              c: wp.array(dtype=wp.float64), ref: wp.array(dtype=wp.float64),
              out: wp.array(dtype=wp.float64), axis: int, ny: int, nz: int):
    # WY transports the initially less abundant constituent. Outflow was
    # limited on shared faces. Total inflow <= 1/2 per resident substep.
    q = wp.tid()
    pair = sweep_faces(q, axis, ny, nz)
    i = pair[0]
    j = pair[1]
    z = wp.float64(0.)
    one = wp.float64(1.)
    v = p[q]
    l = f[i]
    r = f[j]
    if ref[q] > z:
        v = one-v
        l = c[i]-l
        r = c[j]-r
    rem = v-(wp.max(-l,z)+wp.max(r,z))
    if rem < z and rem >= wp.float64(-2.e-15):
        rem = z  # subtraction roundoff only
    v = rem+(wp.max(l,z)+wp.max(-r,z))
    if v > one and v <= one + wp.float64(2.e-15):
        v = one  # addition roundoff only
    if ref[q] > z:
        v = one-v
    out[q] = v


@wp.kernel
def _mac_sweep(mass: wp.array(dtype=wp.float64), flux: wp.array(dtype=wp.float64),
               u: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
               d: int, axis: int, nx: int, ny: int, nz: int):
    # MAC volume at face d contains two half cells. Its throughputs are
    # averages of the same two primal fluxes, including for axis == d.
    f = wp.tid()
    stride = wp.vec3i(ny*nz, nz, 1)
    shape = wp.vec3i(nx, ny, nz)
    pos = (f/stride[d])%(shape[d]+1)
    if pos == 0 or pos == shape[d]:
        out[f] = wp.float64(0.)
        return
    right = f-(f/(stride[d]*(shape[d]+1)))*stride[d]
    left = right-stride[d]
    a = sweep_faces(left, axis, ny, nz)
    b = sweep_faces(right, axis, ny, nz)
    # Omit common factors rho*cell_volume/2 from mass and both fluxes.
    lo = flux[a[0]]+flux[b[0]]
    hi = flux[a[1]]+flux[b[1]]
    step = stride[axis]
    if axis < d:
        step += stride[axis]/shape[d]
    z = wp.float64(0.)
    stay = wp.max(z, (mass[left]+mass[right])-(wp.max(-lo,z)+wp.max(hi,z)))
    m = stay
    mom = stay*u[f]
    if lo > z:
        m += lo
        mom += lo*u[f-step]
    if hi < z:
        m -= hi
        mom -= hi*u[f+step]
    out[f] = z
    if m > z:
        out[f] = mom/m


@wp.kernel
def _mass_sweep(mass: wp.array(dtype=wp.float64), flux: wp.array(dtype=wp.float64),
                axis: int, ny: int, nz: int):
    # Do not advect the artificial directional WY dilation. It cancels
    # after three sweeps for projected metal. Use exact flux-form mass.
    q = wp.tid()
    pair = sweep_faces(q, axis, ny, nz)
    mass[q] += flux[pair[0]]-flux[pair[1]]


def advect_mac(velocity, mass, scratch, fluxes, order, shape):
    """In-place split advection. mass is a disposable copy of substep C."""
    for axis in order:
        for d, u in enumerate(velocity):
            wp.launch(_mac_sweep, dim=u.size, inputs=[
                mass, fluxes[axis], u, scratch, d, axis, *shape], device=u.device)
            wp.copy(u, scratch, count=u.size)
        wp.launch(_mass_sweep, dim=mass.size, inputs=[
            mass, fluxes[axis], axis, *shape[1:]], device=mass.device)
