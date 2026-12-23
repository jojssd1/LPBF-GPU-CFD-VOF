"""Balanced capillary pressure gradient for the resident single-phase solve."""
import warp as wp


@wp.kernel
def void_capillary_jump(left: wp.array(dtype=wp.int32), right: wp.array(dtype=wp.int32),
                        phi: wp.array(dtype=wp.float64), kappa: wp.array(dtype=wp.float64),
                        jump: wp.array(dtype=wp.float64), sigma: wp.float64, threshold: wp.float64):
    # Pressure is identically zero off the active set. Using precisely its
    # face difference gives a discrete gradient for constant sigma*kappa,
    # including nearly equal fractions and faces crossing the active set.
    f = wp.tid()
    i = left[f]
    j = right[f]
    a = phi[i]
    b = phi[j]
    if a < threshold:
        a = wp.float64(0.)
    if b < threshold:
        b = wp.float64(0.)
    if a != b:
        k = wp.float64(.5)*(kappa[i]+kappa[j])
        if a == wp.float64(0.):
            k = kappa[j]
        if b == wp.float64(0.):
            k = kappa[i]
        jump[f] += sigma*k*(b-a)


@wp.func
def _sample(p: wp.array(dtype=wp.float64), pos: wp.vec3i, size: wp.vec3i, mirror: int):
    i = pos[0]
    j = pos[1]
    k = pos[2]
    if j < 0 and mirror != 0:
        j = -1-j
    if i < 0 or i >= size[0] or j < 0 or j >= size[1] or k < 0 or k >= size[2]:
        return wp.float64(-1.)
    return p[(i*size[1]+j)*size[2]+k]


@wp.kernel
def _height_curvature(p: wp.array(dtype=wp.float64), normal: wp.array(dtype=wp.float64),
                      height_k: wp.array(dtype=wp.float64), weight: wp.array(dtype=wp.float64),
                      size: wp.vec3i, h: wp.vec3d, mirror: int, threshold: wp.float64):
    # Construct the local graph on the dominant PLIC axis. Accept only
    # columns crossing the resolved interface once. Thin transport tails
    # count in the integral but cannot invalidate a column. Height is metal
    # column length, so reversing the axis leaves the sign of kappa intact.
    q = wp.tid()
    weight[q] = wp.float64(0.)
    height_k[q] = wp.float64(0.)
    if p[q] <= wp.float64(0.) or p[q] >= wp.float64(1.):
        return
    m = wp.vec3d(normal[3*q]/h[0], normal[3*q+1]/h[1], normal[3*q+2]/h[2])
    axis = int(0)
    if wp.abs(m[1]) > wp.abs(m[axis]):
        axis = 1
    if wp.abs(m[2]) > wp.abs(m[axis]):
        axis = 2
    if m[axis] == wp.float64(0.):
        return
    a = (axis+1)%3
    b = (axis+2)%3
    pos = wp.vec3i(q/(size[1]*size[2]), (q/size[2])%size[1], q%size[2])
    sign = int(1)
    if m[axis] < wp.float64(0.):
        sign = -1
    heights = wp.mat33d()
    for col in range(9):
        g = pos
        g[a] = pos[a]+col/3-1
        g[b] = pos[b]+col%3-1
        total = wp.float64(0.)
        prev = wp.float64(1.)
        for layer in range(7):
            g[axis] = pos[axis]+sign*(layer-3)
            v = _sample(p, g, size, mirror)
            if v < wp.float64(0.) or v > prev+threshold:
                return
            if layer == 0 and v < wp.float64(1.)-threshold:
                return
            total += v
            prev = v
        if prev >= threshold:
            return
        heights[col/3, col%3] = total*h[axis]
    one = wp.float64(1.)
    two = wp.float64(2.)
    x = (heights[2,1]-heights[0,1])/(two*h[a])
    y = (heights[1,2]-heights[1,0])/(two*h[b])
    xx = (heights[2,1]+heights[0,1]-two*heights[1,1])/(h[a]*h[a])
    yy = (heights[1,2]+heights[1,0]-two*heights[1,1])/(h[b]*h[b])
    xy = (heights[2,2]-heights[2,0]-heights[0,2]+heights[0,0])/(wp.float64(4.)*h[a]*h[b])
    den = one+x*x+y*y
    k_val = -((one+y*y)*xx+(one+x*x)*yy-two*x*y*xy)/(den*wp.sqrt(den))
    k_lim = one/wp.min(h[0], wp.min(h[1], h[2]))
    height_k[q] = wp.clamp(k_val, -k_lim, k_lim)
    weight[q] = p[q]*(one-p[q])


@wp.kernel
def _extend_kappa(p: wp.array(dtype=wp.float64), height_k: wp.array(dtype=wp.float64),
                  weight: wp.array(dtype=wp.float64), result: wp.array(dtype=wp.float64),
                  size: wp.vec3i, mirror: int, threshold: wp.float64):
    # Extend reliable mixed-cell samples to the active pressure stencil.
    # Leave the existing hybrid estimate intact where a graph cannot be formed.
    q = wp.tid()
    if p[q] < threshold:
        return
    pos = wp.vec3i(q/(size[1]*size[2]), (q/size[2])%size[1], q%size[2])
    if p[q] >= wp.float64(1.):
        interior = int(1)
        for axis in range(3):
            side = pos
            side[axis] = pos[axis]-1
            if _sample(p, side, size, mirror) < wp.float64(1.):
                interior = 0
            side[axis] = pos[axis]+1
            if _sample(p, side, size, mirror) < wp.float64(1.):
                interior = 0
        if interior != 0:
            return
    total = wp.float64(0.)
    denom = wp.float64(0.)
    for l in range(27):
        r = pos + wp.vec3i(l/9-1, (l/3)%3-1, l%3-1)
        w = _sample(weight,r,size,mirror)
        if w > wp.float64(0.):
            total += w*_sample(height_k,r,size,mirror)
            denom += w
    if denom > wp.float64(0.):
        result[q] = total/denom


def refine_curvature(state, planes, mirror):
    if not hasattr(state, "_height_k"):
        state._height_k = wp.zeros_like(state.phi)
        state._height_weight = wp.zeros_like(state.phi)
    grid = wp.vec3i(*state.shape)
    step = wp.vec3d(state.dx, state.dy, state.dz)
    wp.launch(_height_curvature, dim=state.nc, inputs=[
        state.phi, planes[0], state._height_k, state._height_weight, grid, step, int(mirror),
        wp.float64(state.void_thr)],
        device=state.phi.device)
    wp.launch(_extend_kappa, dim=state.nc, inputs=[
        state.phi, state._height_k, state._height_weight, state.kappa_raw, grid, int(mirror),
        wp.float64(state.void_thr)], device=state.phi.device)
