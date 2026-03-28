import os
import time
import traceback
import functools
import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import flax.linen as nn
from flax import serialization
import requests

# =============================================================================
# Discord Notification
# =============================================================================
DISCORD_WEBHOOK_URL = "https://discordapp.com/api/webhooks/1473922778678693970/5demVGFqj3qSrznYADoI45BNICjBHCahTZlc9k44ZvTcPuhyA8C7MmHu8sCiekOAFjUc"

def send_discord_error(error_msg, title="Error Traceback"):
    if len(error_msg) > 3900:
        error_msg = error_msg[:3900] + "\n... (truncated)"
    data = {"content": "**[multi_v2] Error occurred!**", "embeds": [{"title": title, "description": f"```python\n{error_msg}\n```", "color": 16711680}]}
    try: requests.post(DISCORD_WEBHOOK_URL, json=data, timeout=10)
    except: pass

def send_discord_success(message):
    data = {"content": "**[multi_v2] Execution completed!**", "embeds": [{"title": "2D Inference Summary", "description": message, "color": 65280}]}
    try: requests.post(DISCORD_WEBHOOK_URL, json=data, timeout=10)
    except: pass

# =============================================================================
# 1. 시스템 설정 및 디렉토리 관리
# =============================================================================
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

def ensure_dir(d):
    if not os.path.exists(d): os.makedirs(d)

def safe_plot(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        outpath = kwargs.get('outpath', args[-1] if args else 'Unknown Path')
        try:
            func(*args, **kwargs)
            print(f"[Success] Generated plot: {outpath}")
        except Exception as e:
            print(f"\n[Error] Failed to generate plot ({outpath}). Debug info:")
            traceback.print_exc()
            print("-" * 50)
    return wrapper

def write_tex_value(path, value, fmt):
    try:
        with open(path, "w") as f:
            f.write(fmt.format(value))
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
    return jnp.stack([rho * un, rho * u * un + p * nx, rho * v * un + p * ny, (E + p) * un], axis=-1)

def positivity_scaling_2d(U, gamma, eps=1e-12):
    rho, u, v, p = primitive2d_from_conservative(U, gamma)
    rho = jnp.maximum(rho, eps)
    Emin = 0.5 * rho * (u**2 + v**2) + eps / (gamma - 1.0)
    E = jnp.maximum(U[..., 3], Emin)
    return jnp.stack([rho, rho * u, rho * v, E], axis=-1)

# =============================================================================
# 3. Base Fluxes (LLF, HLLE, HLLC)
# =============================================================================
def llf_flux_normal(U_L, U_R, nx, ny, gamma):
    FL, FR = flux2d_normal(U_L, nx, ny, gamma), flux2d_normal(U_R, nx, ny, gamma)
    rhoL, uL, vL, pL = primitive2d_from_conservative(U_L, gamma)
    rhoR, uR, vR, pR = primitive2d_from_conservative(U_R, gamma)
    cL, cR = sound_speed(rhoL, pL, gamma), sound_speed(rhoR, pR, gamma)
    unL, unR = uL * nx + vL * ny, uR * nx + vR * ny
    a = jnp.maximum(jnp.abs(unL) + cL, jnp.abs(unR) + cR)
    return 0.5 * (FL + FR) - 0.5 * a[..., None] * (U_R - U_L)

def hlle_flux_normal_2d(U_L, U_R, nx, ny, gamma):
    FL, FR = flux2d_normal(U_L, nx, ny, gamma), flux2d_normal(U_R, nx, ny, gamma)
    rhoL, uL, vL, pL = primitive2d_from_conservative(U_L, gamma)
    rhoR, uR, vR, pR = primitive2d_from_conservative(U_R, gamma)
    cL, cR = sound_speed(rhoL, pL, gamma), sound_speed(rhoR, pR, gamma)
    unL, unR = uL * nx + vL * ny, uR * nx + vR * ny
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
        
    U_star_L, U_star_R = compute_star(U_L, rhoL, unL, utL, pL, sL), compute_star(U_R, rhoR, unR, utR, pR, sR)
    FL, FR = flux2d_normal(U_L, nx, ny, gamma), flux2d_normal(U_R, nx, ny, gamma)
    F_star_L, F_star_R = FL + sL[..., None] * (U_star_L - U_L), FR + sR[..., None] * (U_star_R - U_R)
    
    return jnp.where((sL >= 0.0)[..., None], FL,
           jnp.where(((sL < 0.0) & (sStar >= 0.0))[..., None], F_star_L,
           jnp.where(((sStar < 0.0) & (sR >= 0.0))[..., None], F_star_R, FR)))

# =============================================================================
# 4. Swin Transformer 핵심 모듈 (훈련 코드와 동일해야 함)
# =============================================================================
class TokenDictionary:
    def __init__(self):
        self.codebook = jnp.array([
            [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 
            [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.34, 0.33, 0.33]
        ], dtype=jnp.float32)
        self.num_tokens = len(self.codebook)

def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.reshape((B, H // window_size[0], window_size[0], W // window_size[1], window_size[1], C))
    windows = jnp.transpose(x, (0, 1, 3, 2, 4, 5)).reshape((-1, window_size[0] * window_size[1], C))
    return windows

def window_reverse(windows, window_size, H, W):
    B = windows.shape[0] // ((H // window_size[0]) * (W // window_size[1]))
    x = windows.reshape((B, H // window_size[0], W // window_size[1], window_size[0], window_size[1], -1))
    x = jnp.transpose(x, (0, 1, 3, 2, 4, 5)).reshape((B, H, W, -1))
    return x

class WindowAttention(nn.Module):
    dim: int
    num_heads: int

    @nn.compact
    def __call__(self, x):
        B, N, C = x.shape
        head_dim = C // self.num_heads
        
        qkv = nn.Dense(C * 3, use_bias=False)(x)
        qkv = qkv.reshape((B, N, 3, self.num_heads, head_dim))
        qkv = jnp.transpose(qkv, (2, 0, 3, 1, 4))
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ jnp.swapaxes(k, -2, -1)) * (head_dim ** -0.5)
        attn = nn.softmax(attn, axis=-1)
        
        out = (attn @ v).transpose((0, 2, 1, 3)).reshape((B, N, C))
        return nn.Dense(C)(out)

class SwinBlock(nn.Module):
    dim: int
    num_heads: int
    window_size: tuple = (10, 10)
    shift_size: tuple = (0, 0)

    @nn.compact
    def __call__(self, x):
        B, H, W, C = x.shape
        shortcut = x
        x_norm = nn.LayerNorm()(x)

        if self.shift_size[0] > 0 or self.shift_size[1] > 0:
            shifted_x = jnp.roll(x_norm, shift=(-self.shift_size[0], -self.shift_size[1]), axis=(1, 2))
        else:
            shifted_x = x_norm

        x_windows = window_partition(shifted_x, self.window_size)
        attn_windows = WindowAttention(dim=self.dim, num_heads=self.num_heads)(x_windows)
        
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)
        if self.shift_size[0] > 0 or self.shift_size[1] > 0:
            x_attn = jnp.roll(shifted_x, shift=(self.shift_size[0], self.shift_size[1]), axis=(1, 2))
        else:
            x_attn = shifted_x

        x = shortcut + x_attn
        shortcut = x
        x_norm = nn.LayerNorm()(x)
        x_ffn = nn.Dense(self.dim * 4)(x_norm)
        x_ffn = nn.gelu(x_ffn)
        x_ffn = nn.Dense(self.dim)(x_ffn)
        
        return shortcut + x_ffn

class SwinCFDDecoder(nn.Module):
    num_tokens: int = 7
    hidden_dim: int = 64
    num_heads: int = 4
    window_size: tuple = (10, 10)

    @nn.compact
    def __call__(self, state_features_2d):
        x = nn.Dense(self.hidden_dim)(state_features_2d)
        
        x = SwinBlock(dim=self.hidden_dim, num_heads=self.num_heads, 
                      window_size=self.window_size, shift_size=(0, 0))(x)
        
        shift = (self.window_size[0] // 2, self.window_size[1] // 2)
        x = SwinBlock(dim=self.hidden_dim, num_heads=self.num_heads, 
                      window_size=self.window_size, shift_size=shift)(x)
        
        x = nn.LayerNorm()(x)
        logits = nn.Dense(self.num_tokens)(x)
        return logits

def apply_admissibility_mask(UL, UR, all_token_fluxes, dt, ds, gamma):
    # 물리적으로 올바른 안전망: 극단적인 진공 상태만 체크
    rhoL, _, _, pL = primitive2d_from_conservative(UL, gamma)
    rhoR, _, _, pR = primitive2d_from_conservative(UR, gamma)
    
    # 밀도나 압력이 위험 수준(1e-4) 이상이면 안전하다고 판단
    is_safe = (rhoL > 1e-4) & (pL > 1e-4) & (rhoR > 1e-4) & (pR > 1e-4)
    
    # 기본적으로 모두 True인 마스크 생성 (Nx, Ny, 7)
    mask = jnp.ones(all_token_fluxes.shape[:-1], dtype=bool)
    
    # 위험 구역에서는 모든 토큰을 일단 False로 차단
    safe_mask = jnp.where(is_safe[..., None], mask, False)
    
    # [핵심] 0번 토큰(LLF)은 언제나 True 보장 (최후의 보루)
    final_mask = safe_mask.at[..., 0].set(True)
    return final_mask

# =============================================================================
# 5. 공간/시간 업데이트 (순수 추론 로직 복원)
# =============================================================================
@functools.partial(jax.jit, static_argnames=["gamma", "mode"])
def step_fv_2d_jax(U, dx, dy, dt, gamma, mode, model_params=None):
    U_Rx, U_Ry = jnp.roll(U, -1, axis=1), jnp.roll(U, -1, axis=0)
    
    mask_rate, fall_rate = jnp.array(0.0), jnp.array(0.0)
    Tx, Ty = jnp.zeros(U.shape[:2], dtype=jnp.int32), jnp.zeros(U.shape[:2], dtype=jnp.int32)
    
    if mode == "llf":
        Fx = llf_flux_normal(U, U_Rx, 1.0, 0.0, gamma)
        Fy = llf_flux_normal(U, U_Ry, 0.0, 1.0, gamma)
    elif mode == "hlle":
        Fx = hlle_flux_normal_2d(U, U_Rx, 1.0, 0.0, gamma)
        Fy = hlle_flux_normal_2d(U, U_Ry, 0.0, 1.0, gamma)
    elif mode == "hllc":
        Fx = hllc_flux_normal_2d(U, U_Rx, 1.0, 0.0, gamma)
        Fy = hllc_flux_normal_2d(U, U_Ry, 0.0, 1.0, gamma)
    elif mode == "swin_cdcfd":
        token_dict = TokenDictionary()
        decoder = SwinCFDDecoder()
        
        def get_ml_flux(UL, UR, nx, ny, ds):
            F_llf = llf_flux_normal(UL, UR, nx, ny, gamma)
            F_hlle = hlle_flux_normal_2d(UL, UR, nx, ny, gamma)
            F_hllc = hllc_flux_normal_2d(UL, UR, nx, ny, gamma)
            base_fluxes = jnp.stack([F_llf, F_hlle, F_hllc], axis=-2)
            all_fluxes = jnp.einsum('...kd, tk -> ...td', base_fluxes, token_dict.codebook)
            
            mask = apply_admissibility_mask(UL, UR, all_fluxes, dt, ds, gamma)
            
            rhoL, uL, vL, pL = primitive2d_from_conservative(UL, gamma)
            rhoR, uR, vR, pR = primitive2d_from_conservative(UR, gamma)
            p_ratio = pR / jnp.maximum(pL, 1e-12)
            features = jnp.stack([rhoR-rhoL, uR-uL, vR-vL, pR-pL, p_ratio], axis=-1)
            
            # Swin Transformer 배치 차원 추가
            features_2d = jnp.expand_dims(features, axis=0)
            logits = decoder.apply(model_params, features_2d)
            logits = jnp.squeeze(logits, axis=0)
            
            # [수정] 플럭스 연산과 통계 연산을 엄격히 분리
            masked_logits = jnp.where(mask, logits, -1e9)
            best_idx = jnp.argmax(masked_logits, axis=-1)
            best_flux = jnp.take_along_axis(all_fluxes, best_idx[..., None, None], axis=-2).squeeze(-2)
            
            return best_flux, best_idx, 1.0 - jnp.mean(mask), jnp.mean(best_idx == 0)

        Fx, Tx, m_x, f_x = get_ml_flux(U, U_Rx, 1.0, 0.0, dx)
        Fy, Ty, m_y, f_y = get_ml_flux(U, U_Ry, 0.0, 1.0, dy)
        mask_rate = 0.5 * (m_x + m_y)
        fall_rate = 0.5 * (f_x + f_y)
        
    Fx_prev, Fy_prev = jnp.roll(Fx, 1, axis=1), jnp.roll(Fy, 1, axis=0)
    Unew = U - (dt / dx) * (Fx - Fx_prev) - (dt / dy) * (Fy - Fy_prev)
    
    rho_raw, _, _, p_raw = primitive2d_from_conservative(Unew, gamma, eps=-1.0)
    neg_rate = jnp.mean((rho_raw <= 1e-6) | (p_raw <= 1e-6))
    Unew = positivity_scaling_2d(Unew, gamma)
    
    return Unew, Tx, Ty, mask_rate, fall_rate, neg_rate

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

def compute_tv_2d(rho):
    tv_x = jnp.sum(jnp.abs(rho[1:, :] - rho[:-1, :]))
    tv_y = jnp.sum(jnp.abs(rho[:, 1:] - rho[:, :-1]))
    return float(tv_x + tv_y)

def run_simulation(Nx, Ny, T, gamma, cfl, mode, model_params=None, ref_snaps=None):
    dx, dy = 1.0 / (Nx - 1), 1.0 / (Ny - 1)
    U = init_2d_shock_vortex(Nx, Ny, gamma)
    
    dt_warm = compute_dt_2d(U, dx, dy, cfl, gamma)
    _ = step_fv_2d_jax(U, dx, dy, dt_warm, gamma, mode, model_params)
    
    t, steps = 0.0, 0
    times, err_t, mask_stats, fall_stats, snaps = [], [], [], [], [U]
    Tx_acc = None
    start = time.time()
    
    print(f"Running 2D Euler [{mode.upper()}] ...")
    while t < T - 1e-15:
        dt = compute_dt_2d(U, dx, dy, cfl, gamma)
        if t + dt > T: dt = T - t
        U, Tx, Ty, m_rate, f_rate, n_rate = step_fv_2d_jax(U, dx, dy, dt, gamma, mode, model_params)
        t += dt
        
        times.append(float(t))
        if mode == "swin_cdcfd":
            mask_stats.append(float(m_rate))
            fall_stats.append(float(f_rate))
            Tx_acc = Tx
            
        if ref_snaps is not None and steps < len(ref_snaps):
            rho_curr = primitive2d_from_conservative(U, gamma)[0]
            rho_ref = primitive2d_from_conservative(ref_snaps[steps], gamma)[0]
            err_t.append(float(jnp.mean(jnp.abs(rho_curr - rho_ref))))
            
        snaps.append(U)
        steps += 1
        
    jax.block_until_ready(U)
    ms_per_step = 1000.0 * (time.time() - start) / max(steps, 1)
    rho_final = primitive2d_from_conservative(U, gamma)[0]
    final_metrics = {"neg_rate": float(n_rate) * 100, "tv_rho": compute_tv_2d(rho_final)}
    if err_t: final_metrics["l1_rho"] = err_t[-1]
    
    print(f"[{mode.upper()}] Speed: {ms_per_step:.3f} ms/step | Neg Rate: {final_metrics['neg_rate']:.2f}%")
    return {
        "U": U, "Tx": Tx_acc, "times": times, "err_t": err_t, "snaps": snaps,
        "mask_stats": mask_stats, "fall_stats": fall_stats, "final": final_metrics, "ms": ms_per_step
    }

# =============================================================================
# 7. 종합 시각화 파이프라인
# =============================================================================
@safe_plot
def plot_fig1_rollout_error(results, outpath):
    plt.figure(figsize=(7, 5))
    times = results["hllc"]["times"]
    
    for m, label, color in zip(["llf", "hlle", "swin_cdcfd"], ["LLF", "HLLE", "Swin CD-CFD"], ["green", "salmon", "blue"]):
        err_t = results[m]["err_t"]
        if err_t:
            plt.plot(times[:len(err_t)], err_t, label=f"{label} (vs HLLC)", color=color)
            
    plt.xlabel("Time (s)")
    plt.ylabel("L1 Error of Density")
    plt.title("2D Rollout Error Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

@safe_plot
def plot_fig2_negativity(results, outpath):
    plt.figure(figsize=(8, 4))
    methods = ["llf", "hlle", "hllc", "swin_cdcfd"]
    labels = ["LLF", "HLLE", "HLLC", "SWIN"]
    vals = [results[m]["final"]["neg_rate"] for m in methods]
    plt.bar(labels, vals, color=['green', 'salmon', 'red', 'skyblue'], edgecolor='black')
    plt.ylabel("Negativity Rate (%)")
    plt.title("Physical Violations by Method")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

@safe_plot
def plot_fig3_token_map(Tx, outpath):
    if Tx is None: return
    plt.figure(figsize=(8, 6))
    img = plt.imshow(np.array(Tx).T, aspect="auto", origin="lower", cmap='viridis', vmin=0, vmax=6)
    cbar = plt.colorbar(img)
    cbar.set_label("Token Index (0=LLF)")
    plt.title("Token Selection Map at Final Time (Swin CD-CFD)")
    plt.xlabel("X Index")
    plt.ylabel("Y Index")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

@safe_plot
def plot_fig4_tradeoff(results, outpath):
    plt.figure(figsize=(7, 5))
    colors = {"llf": "green", "hlle": "salmon", "hllc": "red", "swin_cdcfd": "blue"}
    
    for m in ["llf", "hlle", "hllc", "swin_cdcfd"]:
        r = results[m]["final"]
        l1 = r.get("l1_rho", 0.0) if m != "hllc" else 0.0
        label = m.upper().replace("_", " ")
        plt.scatter(r["tv_rho"], l1, label=label, s=100, color=colors[m], edgecolor='black')
        
    plt.xlabel("Total Variation of Density (Dissipation proxy)")
    plt.ylabel("Final L1 Error (vs HLLC)")
    plt.title("Accuracy vs Dissipation Trade-off")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

@safe_plot
def plot_fig5_token_stats(results, outpath):
    plt.figure(figsize=(10, 4))
    res = results.get("swin_cdcfd")
    if not res: return
    
    times = res["times"]
    mask = res.get("mask_stats", [])
    fall = res.get("fall_stats", [])
    
    plt.subplot(1, 2, 1)
    if mask: plt.plot(times[:len(mask)], mask, color='purple')
    plt.xlabel("Time (s)"); plt.ylabel("Masked-token Fraction"); plt.title("Tokens Rejected (Safe-set)")
    
    plt.subplot(1, 2, 2)
    if fall: plt.plot(times[:len(fall)], fall, color='orange')
    plt.xlabel("Time (s)"); plt.ylabel("Fallback Usage (LLF)"); plt.title("Fallback Token Usage")
    
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

@safe_plot
def plot_fig6_physical_states(results, gamma, outpath):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    methods = ["llf", "hlle", "hllc", "swin_cdcfd"]
    titles = ["LLF", "HLLE", "HLLC", "Swin CD-CFD"]
    
    for ax, m, title in zip(axes.flatten(), methods, titles):
        rho, _, _, _ = primitive2d_from_conservative(results[m]["U"], gamma)
        im = ax.imshow(np.array(rho).T, origin="lower", cmap="plasma", aspect='auto')
        ax.set_title(f"Density ({title})")
        fig.colorbar(im, ax=ax)
        
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def main():
    fig_dir, tab_dir = "figures_2d_jax_ST", "tables_2d_jax_ST"
    ensure_dir(fig_dir); ensure_dir(tab_dir)
    
    gamma, cfl, Nx, Ny, T = 1.4, 0.4, 400, 200, 0.10
    
    # ---------------------------------------------------------
    # 가중치 파일 로드 (Swin Transformer 모델)
    # ---------------------------------------------------------
    decoder = SwinCFDDecoder()
    dummy_input = jnp.ones((1, Nx, Ny, 5)) 
    key = jax.random.PRNGKey(0)
    model_params = decoder.init(key, dummy_input)
    
    weights_path = "swin_cdcfd_weights.msgpack"
    if os.path.exists(weights_path):
        with open(weights_path, "rb") as f:
            bytes_output = f.read()
        model_params = serialization.from_bytes(model_params, bytes_output)
        print(f"✅ Successfully loaded Swin Transformer weights from '{weights_path}'!")
    else:
        print(f"⚠️ Warning: '{weights_path}' not found! Using random initialization.")
    
    results = {}
    
    # Run Baseline Methods
    results["hllc"] = run_simulation(Nx, Ny, T, gamma, cfl, "hllc")
    ref_snaps = results["hllc"]["snaps"]
    
    for m in ["llf", "hlle"]:
        results[m] = run_simulation(Nx, Ny, T, gamma, cfl, m, ref_snaps=ref_snaps)
        
    # Run Swin CD-CFD
    results["swin_cdcfd"] = run_simulation(Nx, Ny, T, gamma, cfl, "swin_cdcfd", model_params, ref_snaps=ref_snaps)
    
    # Generate All Plots
    plot_fig1_rollout_error(results, outpath=f"{fig_dir}/fig1_rollout_error.pdf")
    plot_fig2_negativity(results, outpath=f"{fig_dir}/fig2_negativity_blowup.pdf")
    plot_fig3_token_map(results["swin_cdcfd"]["Tx"], outpath=f"{fig_dir}/fig3_token_map.pdf")
    plot_fig4_tradeoff(results, outpath=f"{fig_dir}/fig4_tradeoff.pdf")
    plot_fig5_token_stats(results, outpath=f"{fig_dir}/fig5_token_stats.pdf")
    plot_fig6_physical_states(results, gamma, outpath=f"{fig_dir}/fig6_density_comparison.pdf")
    
    # Save Tables
    for m in ["llf", "hlle", "hllc", "swin_cdcfd"]:
        write_tex_value(os.path.join(tab_dir, f"{m}_ms.tex"), results[m]["ms"], "{:.3f}")
        write_tex_value(os.path.join(tab_dir, f"{m}_neg.tex"), results[m]["final"]["neg_rate"], "{:.2f}")

if __name__ == "__main__":
    try:
        main()
        send_discord_success("2D Swin CD-CFD Execution & Visualization Completed Successfully")
    except Exception as e:
        error_trace = traceback.format_exc()
        send_discord_error(error_trace)
        raise