import os
import time
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import flax.linen as nn
from flax import serialization
import functools

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

# =============================================================================
# 1. 물리 기본 함수 
# =============================================================================
def primitive2d_from_conservative(U, gamma, eps=1e-12):
    rho = jnp.maximum(U[..., 0], eps)
    u = U[..., 1] / rho
    v = U[..., 2] / rho
    E = U[..., 3]
    p = (gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2))
    return rho, u, v, jnp.maximum(p, eps)

def conservative2d_from_primitive(rho, u, v, p, gamma):
    E = p / (gamma - 1.0) + 0.5 * rho * (u**2 + v**2)
    return jnp.stack([rho, rho * u, rho * v, E], axis=-1)

def sound_speed(rho, p, gamma): return jnp.sqrt(gamma * p / rho)

def flux2d_normal(U, nx, ny, gamma):
    rho, u, v, p = primitive2d_from_conservative(U, gamma)
    un = u * nx + v * ny
    E = U[..., 3]
    return jnp.stack([rho * un, rho * u * un + p * nx, rho * v * un + p * ny, (E + p) * un], axis=-1)

def positivity_scaling_2d(U, gamma, eps=1e-12):
    rho, u, v, p = primitive2d_from_conservative(U, gamma)
    rho = jnp.maximum(rho, eps)
    E = jnp.maximum(U[..., 3], 0.5 * rho * (u**2 + v**2) + eps / (gamma - 1.0))
    return jnp.stack([rho, rho * u, rho * v, E], axis=-1)

# =============================================================================
# 2. Base Fluxes
# =============================================================================
def llf_flux_normal(U_L, U_R, nx, ny, gamma):
    FL, FR = flux2d_normal(U_L, nx, ny, gamma), flux2d_normal(U_R, nx, ny, gamma)
    rhoL, uL, vL, pL = primitive2d_from_conservative(U_L, gamma)
    rhoR, uR, vR, pR = primitive2d_from_conservative(U_R, gamma)
    a = jnp.maximum(jnp.abs(uL*nx+vL*ny) + sound_speed(rhoL, pL, gamma), 
                    jnp.abs(uR*nx+vR*ny) + sound_speed(rhoR, pR, gamma))
    return 0.5 * (FL + FR) - 0.5 * a[..., None] * (U_R - U_L)

def hlle_flux_normal_2d(U_L, U_R, nx, ny, gamma):
    FL, FR = flux2d_normal(U_L, nx, ny, gamma), flux2d_normal(U_R, nx, ny, gamma)
    rhoL, uL, vL, pL = primitive2d_from_conservative(U_L, gamma)
    rhoR, uR, vR, pR = primitive2d_from_conservative(U_R, gamma)
    cL, cR = sound_speed(rhoL, pL, gamma), sound_speed(rhoR, pR, gamma)
    unL, unR = uL * nx + vL * ny, uR * nx + vR * ny
    sL, sR = jnp.minimum(unL - cL, unR - cR), jnp.maximum(unL + cL, unR + cR)
    mid = (sR[..., None] * FL - sL[..., None] * FR + (sL * sR)[..., None] * (U_R - U_L)) / jnp.maximum(sR - sL, 1e-14)[..., None]
    return jnp.where((sL >= 0.0)[..., None], FL, jnp.where((sR <= 0.0)[..., None], FR, mid))

def hllc_flux_normal_2d(U_L, U_R, nx, ny, gamma, eps=1e-12):
    rhoL, uL, vL, pL = primitive2d_from_conservative(U_L, gamma)
    rhoR, uR, vR, pR = primitive2d_from_conservative(U_R, gamma)
    unL, utL = uL * nx + vL * ny, -uL * ny + vL * nx
    unR, utR = uR * nx + vR * ny, -uR * ny + vR * nx
    cL, cR = sound_speed(rhoL, pL, gamma), sound_speed(rhoR, pR, gamma)
    sL, sR = jnp.minimum(unL - cL, unR - cR), jnp.maximum(unL + cL, unR + cR)
    num = pR - pL + rhoL * unL * (sL - unL) - rhoR * unR * (sR - unR)
    den = rhoL * (sL - unL) - rhoR * (sR - unR)
    sStar = num / jnp.where(jnp.abs(den) < eps, eps, den)
    
    def compute_star(U, rho, un, ut, p, sK):
        factor = rho * (sK - un) / jnp.where(jnp.abs(sK - sStar) < eps, eps, sK - sStar)
        E_star = U[..., 3] / rho + (sStar - un) * (sStar + p / jnp.where(jnp.abs(rho * (sK - un)) < eps, eps, rho * (sK - un)))
        return jnp.stack([factor * 1.0, factor * (sStar * nx - ut * ny), factor * (sStar * ny + ut * nx), factor * E_star], axis=-1)
        
    U_star_L, U_star_R = compute_star(U_L, rhoL, unL, utL, pL, sL), compute_star(U_R, rhoR, unR, utR, pR, sR)
    FL, FR = flux2d_normal(U_L, nx, ny, gamma), flux2d_normal(U_R, nx, ny, gamma)
    F_star_L, F_star_R = FL + sL[..., None] * (U_star_L - U_L), FR + sR[..., None] * (U_star_R - U_R)
    return jnp.where((sL >= 0.0)[..., None], FL, jnp.where(((sL < 0.0) & (sStar >= 0.0))[..., None], F_star_L, jnp.where(((sStar < 0.0) & (sR >= 0.0))[..., None], F_star_R, FR)))

# =============================================================================
# 3. 모델 및 마스킹 
# =============================================================================
class CDCFDTokenDecoder(nn.Module):
    num_tokens: int = 7
    hidden_dim: int = 32
    @nn.compact
    def __call__(self, state_features):
        x = nn.Dense(self.hidden_dim)(state_features)
        x = nn.swish(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.swish(x)
        return nn.Dense(self.num_tokens)(x)

def apply_admissibility_mask(UL, UR, gamma):
    rhoL, _, _, pL = primitive2d_from_conservative(UL, gamma)
    rhoR, _, _, pR = primitive2d_from_conservative(UR, gamma)
    is_safe = (rhoL > 1e-4) & (pL > 1e-4) & (rhoR > 1e-4) & (pR > 1e-4)
    mask = jnp.ones(rhoL.shape + (7,), dtype=bool)
    safe_mask = jnp.where(is_safe[..., None], mask, False)
    return safe_mask.at[..., 0].set(True) # Token 0 은 항상 True 보장

# =============================================================================
# 4. 스텝 및 시뮬레이션 루프
# =============================================================================
@functools.partial(jax.jit, static_argnames=["gamma", "mode"])
def step_fv_2d_jax(U, dx, dy, dt, gamma, mode, model_params=None):
    U_Rx, U_Ry = jnp.roll(U, -1, axis=1), jnp.roll(U, -1, axis=0)
    
    codebook = jnp.array([[1,0,0], [0,1,0], [0,0,1], [0.5,0.5,0], [0,0.5,0.5], [0.5,0,0.5], [0.34,0.33,0.33]], dtype=jnp.float32)
    Tx, Ty = jnp.zeros(U.shape[:2], dtype=jnp.int32), jnp.zeros(U.shape[:2], dtype=jnp.int32)
    mask_rate, fall_rate = jnp.array(0.0), jnp.array(0.0)
    
    if mode == "llf":
        Fx = llf_flux_normal(U, U_Rx, 1.0, 0.0, gamma)
        Fy = llf_flux_normal(U, U_Ry, 0.0, 1.0, gamma)
    elif mode == "hlle":
        Fx = hlle_flux_normal_2d(U, U_Rx, 1.0, 0.0, gamma)
        Fy = hlle_flux_normal_2d(U, U_Ry, 0.0, 1.0, gamma)
    elif mode == "hllc":
        Fx = hllc_flux_normal_2d(U, U_Rx, 1.0, 0.0, gamma)
        Fy = hllc_flux_normal_2d(U, U_Ry, 0.0, 1.0, gamma)
    elif mode == "cdcfd":
        decoder = CDCFDTokenDecoder()
        def get_ml_flux(UL, UR, nx, ny):
            base_fluxes = jnp.stack([llf_flux_normal(UL, UR, nx, ny, gamma), 
                                     hlle_flux_normal_2d(UL, UR, nx, ny, gamma), 
                                     hllc_flux_normal_2d(UL, UR, nx, ny, gamma)], axis=-2)
            all_fluxes = jnp.einsum('...kd, tk -> ...td', base_fluxes, codebook)
            mask = apply_admissibility_mask(UL, UR, gamma)
            
            rhoL, uL, vL, pL = primitive2d_from_conservative(UL, gamma)
            rhoR, uR, vR, pR = primitive2d_from_conservative(UR, gamma)
            features = jnp.stack([rhoR-rhoL, uR-uL, vR-vL, pR-pL, pR/jnp.maximum(pL, 1e-12)], axis=-1)
            
            logits = decoder.apply(model_params, features)
            best_idx = jnp.argmax(jnp.where(mask, logits, -1e9), axis=-1)
            best_flux = jnp.take_along_axis(all_fluxes, best_idx[..., None, None], axis=-2).squeeze(-2)
            
            return best_flux, best_idx, jnp.mean(jnp.logical_not(mask[..., 2]) & (best_idx == 0)), jnp.mean(best_idx == 0)

        Fx, Tx, m_x, f_x = get_ml_flux(U, U_Rx, 1.0, 0.0)
        Fy, Ty, m_y, f_y = get_ml_flux(U, U_Ry, 0.0, 1.0)
        mask_rate = 0.5 * (m_x + m_y)
        fall_rate = 0.5 * (f_x + f_y)
        
    Fx_prev, Fy_prev = jnp.roll(Fx, 1, axis=1), jnp.roll(Fy, 1, axis=0)
    Unew = positivity_scaling_2d(U - (dt/dx)*(Fx-Fx_prev) - (dt/dy)*(Fy-Fy_prev), gamma)
    return Unew, Tx, Ty, mask_rate, fall_rate

def init_2d_shock_vortex(Nx, Ny, gamma):
    x, y = jnp.linspace(0, 1, Nx), jnp.linspace(0, 1, Ny)
    X, Y = jnp.meshgrid(x, y, indexing='ij')
    rho = jnp.where(X < 0.5, 1.0, 0.125); u = jnp.where(X < 0.5, 0.6, 0.0); p = jnp.where(X < 0.5, 1.0, 0.1)
    dxv, dyv = X - 0.25, Y - 0.5
    g = jnp.exp(-(dxv**2 + dyv**2) / (2.0 * 0.08**2))
    u, v = u - 0.05 * dyv * g, 0.05 * dxv * g
    return conservative2d_from_primitive(rho, u, v, p, gamma)

def run_sim(Nx, Ny, T, gamma, cfl, mode, params=None, ref_snaps=None):
    dx, dy = 1.0 / (Nx-1), 1.0 / (Ny-1)
    U = init_2d_shock_vortex(Nx, Ny, gamma)
    
    t, steps = 0.0, 0
    times, err_t, m_stat, f_stat, snaps = [], [], [], [], [U]
    Tx_acc = None
    print(f"Running [{mode.upper()}]...")
    
    start = time.time()
    while t < T - 1e-15:
        rho, u, v, p = primitive2d_from_conservative(U, gamma)
        c = sound_speed(rho, p, gamma)
        dt = jnp.where(jnp.max(jnp.abs(u)+c) < 1e-14, 1e-6, cfl*min(dx, dy)/jnp.max(jnp.abs(u)+c))
        if t + dt > T: dt = T - t
        
        U, Tx, Ty, m_rate, f_rate = step_fv_2d_jax(U, dx, dy, dt, gamma, mode, params)
        t += dt
        
        times.append(float(t))
        if mode == "cdcfd": m_stat.append(float(m_rate)); f_stat.append(float(f_rate)); Tx_acc = Tx
        if ref_snaps: err_t.append(float(jnp.mean(jnp.abs(primitive2d_from_conservative(U, gamma)[0] - primitive2d_from_conservative(ref_snaps[steps], gamma)[0]))))
        snaps.append(U); steps += 1

    jax.block_until_ready(U)
    print(f"Done! Speed: {1000.0*(time.time()-start)/max(steps, 1):.2f} ms/step")
    return {"U": U, "Tx": Tx_acc, "times": times, "err_t": err_t, "snaps": snaps, "m_stat": m_stat, "f_stat": f_stat}

# =============================================================================
# 5. 메인 시각화 및 출력
# =============================================================================
def main():
    Nx, Ny, gamma, cfl, T = 400, 200, 1.4, 0.4, 0.10
    
    decoder = CDCFDTokenDecoder()
    params = decoder.init(jax.random.PRNGKey(0), jnp.ones((1, 5)))
    try:
        with open("vanilla_cdcfd_weights.msgpack", "rb") as f: params = serialization.from_bytes(params, f.read())
        print("✅ Weights Loaded!")
    except: print("⚠️ Weights not found, using random!")

    res = {"hllc": run_sim(Nx, Ny, T, gamma, cfl, "hllc")}
    ref = res["hllc"]["snaps"]
    for m in ["llf", "hlle"]: res[m] = run_sim(Nx, Ny, T, gamma, cfl, m, ref_snaps=ref)
    res["cdcfd"] = run_sim(Nx, Ny, T, gamma, cfl, "cdcfd", params, ref_snaps=ref)

    # 시각화 
    os.makedirs("figures", exist_ok=True)
    
    # Fig 1. Rollout Error
    plt.figure(figsize=(7,5))
    for m, c in zip(["llf", "hlle", "cdcfd"], ["green", "salmon", "blue"]): plt.plot(res["hllc"]["times"][:len(res[m]["err_t"])], res[m]["err_t"], label=m.upper(), color=c)
    plt.legend(); plt.title("L1 Error of Density"); plt.savefig("figures/fig1_error.pdf"); plt.close()
    
    # Fig 3. Token Map
    if res["cdcfd"]["Tx"] is not None:
        plt.figure(figsize=(8,6))
        plt.imshow(np.array(res["cdcfd"]["Tx"]).T, origin="lower", cmap='jet', vmin=0, vmax=6)
        plt.colorbar(label="Token Index"); plt.title("Final Token Selection"); plt.savefig("figures/fig3_token_map.pdf"); plt.close()

    # Fig 6. Density Map
    fig, axes = plt.subplots(2, 2, figsize=(14,10))
    for ax, m in zip(axes.flatten(), ["llf", "hlle", "hllc", "cdcfd"]):
        ax.imshow(np.array(primitive2d_from_conservative(res[m]["U"], gamma)[0]).T, origin="lower", cmap="plasma")
        ax.set_title(m.upper())
    plt.savefig("figures/fig6_density.pdf"); plt.close()

    # 토큰 분포 최종 출력
    unique, counts = np.unique(np.array(res["cdcfd"]["Tx"]), return_counts=True)
    count_dict = dict(zip(unique, counts))
    total = sum(counts)
    
    names = {0:"Pure LLF", 1:"Pure HLLE", 2:"Pure HLLC", 3:"LLF+HLLE", 4:"HLLE+HLLC", 5:"LLF+HLLC", 6:"All Blended"}
    print("\n📊 [Final Token Usage]")
    print("="*40)
    for i in range(7): print(f" Token {i} | {names[i]:<12s} : {count_dict.get(i, 0):,d} ({count_dict.get(i, 0)/total*100:.2f}%)")
    print("="*40)

if __name__ == "__main__":
    main()