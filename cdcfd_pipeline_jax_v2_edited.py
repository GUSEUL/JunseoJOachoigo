import os
import time
import traceback
import functools
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import flax.linen as nn
import requests

# =============================================================================
# Discord Notification
# =============================================================================
DISCORD_WEBHOOK_URL = "https://discordapp.com/api/webhooks/1473922778678693970/5demVGFqj3qSrznYADoI45BNICjBHCahTZlc9k44ZvTcPuhyA8C7MmHu8sCiekOAFjUc"


def send_discord_error(error_msg, title="Error Traceback"):
    """Send error message to Discord via webhook."""
    if len(error_msg) > 3900:
        error_msg = error_msg[:3900] + "\n... (truncated)"
    data = {
        "content": "**[multi_v2] Error occurred during execution!**",
        "embeds": [{
            "title": title,
            "description": f"```python\n{error_msg}\n```",
            "color": 16711680
        }]
    }
    try:
        response = requests.post(DISCORD_WEBHOOK_URL, json=data, timeout=10)
        if response.status_code == 204:
            print("[Discord] Error notification sent successfully")
        else:
            print(f"[Discord] Failed to send notification: {response.status_code}")
    except Exception as e:
        print(f"[Discord] Failed to send notification: {e}")


def send_discord_success(message, results=None):
    """Send success message to Discord via webhook."""
    results_text = ""
    if results:
        for r in results[:10]:
            if r.get('true_values') is not None:
                results_text += f"\n**{r['file']}**:"
                for param, true_v in r['true_values'].items():
                    pred_v = r['predicted_values'].get(param, 'N/A')
                    err = r['percent_errors'].get(param, 'N/A')
                    if isinstance(pred_v, (int, float)) and isinstance(err, (int, float)):
                        results_text += f"\n  {param}: True={true_v:.4f}, Pred={pred_v:.4f}, Error={err:.2f}%"

    if len(results_text) > 3500:
        results_text = results_text[:3500] + "\n... (truncated)"

    data = {
        "content": "**[multi_v2] Execution completed successfully!**",
        "embeds": [{
            "title": "Multi-Parameter Inference Summary (v2)",
            "description": f"{message}{results_text}",
            "color": 65280
        }]
    }
    try:
        response = requests.post(DISCORD_WEBHOOK_URL, json=data, timeout=10)
        if response.status_code == 204:
            print("[Discord] Success notification sent")
    except Exception as e:
        print(f"[Discord] Failed to send notification: {e}")

# =============================================================================
# 1. 시스템 설정 및 디렉토리 관리
# =============================================================================

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def safe_plot(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            func(*args, **kwargs)
            outpath = kwargs.get('outpath', args[-1] if args else 'Unknown Path')
            print(f"[Success] Generated plot: {outpath}")
        except Exception as e:
            outpath = kwargs.get('outpath', 'Unknown Path')
            print(f"\n[Error] Failed to generate plot ({outpath}). Debug info:")
            traceback.print_exc()
            print("-" * 50)
    return wrapper

def write_tex_value(path, value, fmt):
    try:
        with open(path, "w") as f:
            f.write(fmt.format(value))
        print(f"[Success] Wrote TeX file: {path}")
    except Exception as e:
        print(f"[Error] Failed to write TeX file ({path}): {e}")

# =============================================================================
# 2. 물리 방정식 (Primitive <-> Conservative)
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

def sound_speed(rho, p, gamma):
    return jnp.sqrt(gamma * p / rho)

def flux2d_normal(U, nx, ny, gamma):
    rho, u, v, p = primitive2d_from_conservative(U, gamma)
    un = u * nx + v * ny
    E = U[..., 3]
    f1 = rho * un
    f2 = rho * u * un + p * nx
    f3 = rho * v * un + p * ny
    f4 = (E + p) * un
    return jnp.stack([f1, f2, f3, f4], axis=-1)

def positivity_scaling_2d(U, gamma, eps=1e-12):
    rho, u, v, p = primitive2d_from_conservative(U, gamma)
    rho = jnp.maximum(rho, eps)
    kinetic = 0.5 * rho * (u**2 + v**2)
    Emin = kinetic + eps / (gamma - 1.0)
    E = jnp.maximum(U[..., 3], Emin)
    return jnp.stack([rho, rho * u, rho * v, E], axis=-1)

# =============================================================================
# 3. Base Fluxes (LLF, HLLE, HLLC)
# =============================================================================

def llf_flux_normal(U_L, U_R, nx, ny, gamma):
    FL = flux2d_normal(U_L, nx, ny, gamma)
    FR = flux2d_normal(U_R, nx, ny, gamma)
    rhoL, uL, vL, pL = primitive2d_from_conservative(U_L, gamma)
    rhoR, uR, vR, pR = primitive2d_from_conservative(U_R, gamma)
    cL = sound_speed(rhoL, pL, gamma)
    cR = sound_speed(rhoR, pR, gamma)
    unL = uL * nx + vL * ny
    unR = uR * nx + vR * ny
    a = jnp.maximum(jnp.abs(unL) + cL, jnp.abs(unR) + cR)
    return 0.5 * (FL + FR) - 0.5 * a[..., None] * (U_R - U_L)

def hlle_flux_normal_2d(U_L, U_R, nx, ny, gamma):
    FL = flux2d_normal(U_L, nx, ny, gamma)
    FR = flux2d_normal(U_R, nx, ny, gamma)
    rhoL, uL, vL, pL = primitive2d_from_conservative(U_L, gamma)
    rhoR, uR, vR, pR = primitive2d_from_conservative(U_R, gamma)
    cL = sound_speed(rhoL, pL, gamma)
    cR = sound_speed(rhoR, pR, gamma)
    unL = uL * nx + vL * ny
    unR = uR * nx + vR * ny
    sL = jnp.minimum(unL - cL, unR - cR)
    sR = jnp.maximum(unL + cL, unR + cR)
    mid = (sR[..., None] * FL - sL[..., None] * FR + (sL * sR)[..., None] * (U_R - U_L)) / jnp.maximum(sR - sL, 1e-14)[..., None]
    
    return jnp.where((sL >= 0.0)[..., None], FL, jnp.where((sR <= 0.0)[..., None], FR, mid))

def hllc_flux_normal_2d(U_L, U_R, nx, ny, gamma, eps=1e-12):
    rhoL, uL, vL, pL = primitive2d_from_conservative(U_L, gamma)
    rhoR, uR, vR, pR = primitive2d_from_conservative(U_R, gamma)
    
    unL, utL = uL * nx + vL * ny, -uL * ny + vL * nx
    unR, utR = uR * nx + vR * ny, -uR * ny + vR * nx
    cL, cR = sound_speed(rhoL, pL, gamma), sound_speed(rhoR, pR, gamma)
    
    sL = jnp.minimum(unL - cL, unR - cR)
    sR = jnp.maximum(unL + cL, unR + cR)
    
    num = pR - pL + rhoL * unL * (sL - unL) - rhoR * unR * (sR - unR)
    den = rhoL * (sL - unL) - rhoR * (sR - unR)
    sStar = num / jnp.where(jnp.abs(den) < eps, eps, den)
    
    def compute_star(U, rho, un, ut, p, sK):
        factor = rho * (sK - un) / jnp.where(jnp.abs(sK - sStar) < eps, eps, sK - sStar)
        E_star = U[..., 3] / rho + (sStar - un) * (sStar + p / jnp.where(jnp.abs(rho * (sK - un)) < eps, eps, rho * (sK - un)))
        return jnp.stack([factor * 1.0, factor * (sStar * nx - ut * ny), factor * (sStar * ny + ut * nx), factor * E_star], axis=-1)
        
    U_star_L = compute_star(U_L, rhoL, unL, utL, pL, sL)
    U_star_R = compute_star(U_R, rhoR, unR, utR, pR, sR)
    
    FL = flux2d_normal(U_L, nx, ny, gamma)
    FR = flux2d_normal(U_R, nx, ny, gamma)
    F_star_L = FL + sL[..., None] * (U_star_L - U_L)
    F_star_R = FR + sR[..., None] * (U_star_R - U_R)
    
    return jnp.where((sL >= 0.0)[..., None], FL,
           jnp.where(((sL < 0.0) & (sStar >= 0.0))[..., None], F_star_L,
           jnp.where(((sStar < 0.0) & (sR >= 0.0))[..., None], F_star_R, FR)))

# =============================================================================
# 4. Token Dictionary & ML Decoder (Flax)
# =============================================================================

class TokenDictionary:
    def __init__(self):
        # [w_llf, w_hlle, w_hllc]
        self.codebook = jnp.array([
            [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 
            [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.34, 0.33, 0.33]
        ], dtype=jnp.float32)
        self.num_tokens = len(self.codebook)

class CDCFDTokenDecoder(nn.Module):
    num_tokens: int
    hidden_dim: int = 32

    @nn.compact
    def __call__(self, state_features, mask=None):
        x = nn.Dense(self.hidden_dim)(state_features)
        x = nn.swish(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.swish(x)
        logits = nn.Dense(self.num_tokens)(x)
        if mask is not None:
            logits = jnp.where(mask, logits, -1e9)
        return logits

def apply_admissibility_mask(U_L, U_R, all_token_fluxes, dt, ds, gamma):
    U_L_next = U_L[..., None, :] - (dt / ds) * all_token_fluxes
    U_R_next = U_R[..., None, :] + (dt / ds) * all_token_fluxes
    
    def check_valid(U):
        rho, _, _, p = primitive2d_from_conservative(U, gamma)
        return (rho > 1e-6) & (p > 1e-6) & jnp.isfinite(rho) & jnp.isfinite(p)
    
    return check_valid(U_L_next) & check_valid(U_R_next)

# =============================================================================
# 5. 공간/시간 업데이트 (Vectorized Step)
# =============================================================================

@functools.partial(jax.jit, static_argnames=["gamma", "mode"])
def step_fv_2d_jax(U, dx, dy, dt, gamma, mode, model_params=None):
    # Shift Arrays for Left/Right states
    U_Rx, U_Ry = jnp.roll(U, -1, axis=1), jnp.roll(U, -1, axis=0)
    
    if mode == "hlle":
        Fx = hlle_flux_normal_2d(U, U_Rx, 1.0, 0.0, gamma)
        Fy = hlle_flux_normal_2d(U, U_Ry, 0.0, 1.0, gamma)
        Tx, Ty = jnp.zeros(U.shape[:2]), jnp.zeros(U.shape[:2])
    
    elif mode == "cdcfd":
        token_dict = TokenDictionary()
        decoder = CDCFDTokenDecoder(num_tokens=token_dict.num_tokens)
        
        def get_ml_flux(UL, UR, nx, ny, ds):
            F_llf = llf_flux_normal(UL, UR, nx, ny, gamma)
            F_hlle = hlle_flux_normal_2d(UL, UR, nx, ny, gamma)
            F_hllc = hllc_flux_normal_2d(UL, UR, nx, ny, gamma)
            base_fluxes = jnp.stack([F_llf, F_hlle, F_hllc], axis=-2)
            all_fluxes = jnp.einsum('...kd, tk -> ...td', base_fluxes, token_dict.codebook)
            
            mask = apply_admissibility_mask(UL, UR, all_fluxes, dt, ds, gamma)
            
            # Simple features: Difference in primitive variables
            rhoL, uL, vL, pL = primitive2d_from_conservative(UL, gamma)
            rhoR, uR, vR, pR = primitive2d_from_conservative(UR, gamma)
            features = jnp.stack([rhoR-rhoL, uR-uL, vR-vL, pR-pL], axis=-1)
            
            logits = decoder.apply(model_params, features, mask=mask)
            best_idx = jnp.argmax(logits, axis=-1)
            
            # shape matching for take_along_axis
            best_flux = jnp.take_along_axis(all_fluxes, best_idx[..., None, None], axis=-2).squeeze(-2)
            return best_flux, best_idx

        Fx, Tx = get_ml_flux(U, U_Rx, 1.0, 0.0, dx)
        Fy, Ty = get_ml_flux(U, U_Ry, 0.0, 1.0, dy)
        
    Fx_prev, Fy_prev = jnp.roll(Fx, 1, axis=1), jnp.roll(Fy, 1, axis=0)
    
    Unew = U - (dt / dx) * (Fx - Fx_prev) - (dt / dy) * (Fy - Fy_prev)
    Unew = positivity_scaling_2d(Unew, gamma)
    
    return Unew, Tx, Ty

def compute_dt_2d(U, dx, dy, cfl, gamma):
    rho, u, v, p = primitive2d_from_conservative(U, gamma)
    c = sound_speed(rho, p, gamma)
    amax = jnp.max(jnp.maximum(jnp.abs(u) + c, jnp.abs(v) + c))
    return jnp.where(amax < 1e-14, 1e-6, cfl * jnp.minimum(dx, dy) / amax)

# =============================================================================
# 6. 초기화 및 시뮬레이션 루프
# =============================================================================

def init_2d_shock_vortex(Nx, Ny, gamma):
    x, y = jnp.linspace(0, 1, Nx), jnp.linspace(0, 1, Ny)
    X, Y = jnp.meshgrid(x, y, indexing='ij')
    
    x0, xc, yc, beta, r0 = 0.5, 0.25, 0.5, 0.05, 0.08
    rho = jnp.where(X < x0, 1.0, 0.125)
    u = jnp.where(X < x0, 0.6, 0.0)
    p = jnp.where(X < x0, 1.0, 0.1)
    
    dxv, dyv = X - xc, Y - yc
    g = jnp.exp(-(dxv**2 + dyv**2) / (2.0 * r0**2))
    u, v = u - beta * dyv * g, beta * dxv * g
    
    return conservative2d_from_primitive(rho, u, v, p, gamma)

def run_simulation(Nx, Ny, T, gamma, cfl, mode, model_params=None):
    dx, dy = 1.0 / (Nx - 1), 1.0 / (Ny - 1)
    U = init_2d_shock_vortex(Nx, Ny, gamma)
    
    # Warm-up JIT
    dt_warm = compute_dt_2d(U, dx, dy, cfl, gamma)
    _ = step_fv_2d_jax(U, dx, dy, dt_warm, gamma, mode, model_params)
    
    t, steps = 0.0, 0
    Tx_acc = None
    start = time.time()
    
    print(f"Running 2D Euler [{mode}] ...")
    while t < T - 1e-15:
        dt = compute_dt_2d(U, dx, dy, cfl, gamma)
        if t + dt > T: dt = T - t
        U, Tx, Ty = step_fv_2d_jax(U, dx, dy, dt, gamma, mode, model_params)
        t += dt
        steps += 1
        Tx_acc = Tx
        
    jax.block_until_ready(U)
    ms_per_step = 1000.0 * (time.time() - start) / max(steps, 1)
    print(f"[{mode}] Speed: {ms_per_step:.3f} ms/step (Steps: {steps})")
    return U, Tx_acc, ms_per_step

# =============================================================================
# 7. 시각화 로직
# =============================================================================

@safe_plot
def plot_2d_heatmap(field_data, title, cmap, outpath):
    plt.figure(figsize=(8, 6))
    img = plt.imshow(np.array(field_data).T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, aspect='auto')
    plt.colorbar(img, label=title)
    plt.title(f"2D {title} at T=0.10")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()

def main():
    fig_dir, tab_dir = "figures_2d_jax", "tables_2d_jax"
    ensure_dir(fig_dir); ensure_dir(tab_dir)
    
    gamma, cfl, Nx, Ny, T = 1.4, 0.4, 200, 100, 0.10
    
    # Init Flax Decoder Parameters for CDCFD
    decoder = CDCFDTokenDecoder(num_tokens=7)
    dummy_features = jnp.zeros((Nx, Ny, 4))
    key = jax.random.PRNGKey(0)
    model_params = decoder.init(key, dummy_features)
    
    # Run
    U_hlle, _, ms_hlle = run_simulation(Nx, Ny, T, gamma, cfl, "hlle")
    U_cdcfd, Tx_cdcfd, ms_cdcfd = run_simulation(Nx, Ny, T, gamma, cfl, "cdcfd", model_params)
    
    rho_h, _, _, p_h = primitive2d_from_conservative(U_hlle, gamma)
    rho_c, _, _, p_c = primitive2d_from_conservative(U_cdcfd, gamma)
    
    # Plot
    plot_2d_heatmap(rho_c, "Density (CDCFD)", "plasma", outpath=f"{fig_dir}/fig1_density_cdcfd.pdf")
    plot_2d_heatmap(rho_h, "Density (HLLE)", "plasma", outpath=f"{fig_dir}/fig2_density_hlle.pdf")
    plot_2d_heatmap(Tx_cdcfd, "Token Selection Map", "viridis", outpath=f"{fig_dir}/fig3_token_map.pdf")
    
    # Tables
    write_tex_value(os.path.join(tab_dir, "hlle_ms.tex"), ms_hlle, "{:.3f}")
    write_tex_value(os.path.join(tab_dir, "cdcfd_ms.tex"), ms_cdcfd, "{:.3f}")

if __name__ == "__main__":
    try:
        main()
        send_discord_success("2D CD-CFD Execution Completed Successfully")
    except Exception as e:
        error_trace = traceback.format_exc()
        send_discord_error(error_trace)
        raise