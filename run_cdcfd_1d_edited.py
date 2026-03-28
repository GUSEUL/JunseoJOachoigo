# -*- coding: utf-8 -*-
"""
1D CD-CFD: Tokenized Safe-Flux Selection for Euler Equations.
Includes Oracle (Time-interpolated) and Stub (Priority-based) modes.
"""
import os
import time
import math
import numpy as np
import matplotlib.pyplot as plt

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


# ==========================================
# 1. IO 및 유틸리티
# ==========================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def write_tex_value(path, val, fmt="{:.4f}"):
    with open(path, "w", encoding="utf-8") as f:
        f.write(fmt.format(val))

# ==========================================
# 2. 물리 모델 (압축성 오일러 방정식)
# ==========================================
def primitive_from_conservative(U, gamma, eps=1e-12):
    rho = U[0]
    rho_safe = max(rho, eps)
    u = U[1] / rho_safe
    E = U[2]
    p = (gamma - 1.0) * (E - 0.5 * rho * u * u)
    return rho, u, p

def conservative_from_primitive(rho, u, p, gamma):
    E = p / (gamma - 1.0) + 0.5 * rho * u * u
    return np.array([rho, rho * u, E], dtype=np.float64)

def flux_euler(U, gamma):
    rho, u, p = primitive_from_conservative(U, gamma)
    return np.array([rho * u, rho * u * u + p, (U[2] + p) * u], dtype=np.float64)

def sound_speed(rho, p, gamma, eps=1e-12):
    rho_safe = max(rho, eps)
    return math.sqrt(max(gamma * p / rho_safe, 0.0))

def is_admissible(U, gamma, eps=1e-12):
    rho, _, p = primitive_from_conservative(U, gamma)
    if not np.isfinite(rho) or not np.isfinite(p):
        return False
    return (rho > eps) and (p > eps)

def positivity_scaling(Ui, gamma, eps=1e-12):
    rho, u, p = primitive_from_conservative(Ui, gamma)
    rho = max(rho, eps)
    kinetic = 0.5 * rho * u * u
    internal_min = eps / (gamma - 1.0)
    E = max(Ui[2], kinetic + internal_min)
    return np.array([rho, rho * u, E], dtype=np.float64)

# ==========================================
# 3. 플럭스 함수 모음 (Candidate Fluxes)
# ==========================================
def wavespeed_bound(U_L, U_R, gamma):
    rhoL, uL, pL = primitive_from_conservative(U_L, gamma)
    rhoR, uR, pR = primitive_from_conservative(U_R, gamma)
    cL = sound_speed(rhoL, pL, gamma)
    cR = sound_speed(rhoR, pR, gamma)
    return max(abs(uL) + cL, abs(uR) + cR)

def flux_llf(U_L, U_R, gamma):
    FL = flux_euler(U_L, gamma)
    FR = flux_euler(U_R, gamma)
    a = wavespeed_bound(U_L, U_R, gamma)
    return 0.5 * (FL + FR) - 0.5 * a * (U_R - U_L)

def flux_hlle(U_L, U_R, gamma):
    FL = flux_euler(U_L, gamma)
    FR = flux_euler(U_R, gamma)
    rhoL, uL, pL = primitive_from_conservative(U_L, gamma)
    rhoR, uR, pR = primitive_from_conservative(U_R, gamma)
    cL = sound_speed(rhoL, pL, gamma)
    cR = sound_speed(rhoR, pR, gamma)
    sL = min(uL - cL, uR - cR)
    sR = max(uL + cL, uR + cR)
    
    if sL >= 0.0: return FL
    if sR <= 0.0: return FR
    return (sR * FL - sL * FR + sL * sR * (U_R - U_L)) / (sR - sL)

def flux_hllc(U_L, U_R, gamma):
    FL = flux_euler(U_L, gamma)
    FR = flux_euler(U_R, gamma)
    rhoL, uL, pL = primitive_from_conservative(U_L, gamma)
    rhoR, uR, pR = primitive_from_conservative(U_R, gamma)
    cL = sound_speed(rhoL, pL, gamma)
    cR = sound_speed(rhoR, pR, gamma)
    sL = min(uL - cL, uR - cR)
    sR = max(uL + cL, uR + cR)
    
    sM_den = rhoL * (sL - uL) - rhoR * (sR - uR)
    if abs(sM_den) < 1e-14:
        return flux_hlle(U_L, U_R, gamma) # fallback for division by zero
    sM = ((pR - pL) + rhoL * uL * (sL - uL) - rhoR * uR * (sR - uR)) / sM_den
    
    if sL >= 0.0: return FL
    if sR <= 0.0: return FR
    
    if sM >= 0.0:
        rhoSL = rhoL * (sL - uL) / (sL - sM)
        ESL = (U_L[2] / rhoL + (sM - uL) * (sM + pL / (rhoL * (sL - uL)))) * rhoSL
        USL = np.array([rhoSL, rhoSL * sM, ESL], dtype=np.float64)
        return FL + sL * (USL - U_L)
    else:
        rhoSR = rhoR * (sR - uR) / (sR - sM)
        ESR = (U_R[2] / rhoR + (sM - uR) * (sM + pR / (rhoR * (sR - uR)))) * rhoSR
        USR = np.array([rhoSR, rhoSR * sM, ESR], dtype=np.float64)
        return FR + sR * (USR - U_R)

# ==========================================
# 4. 재구성 및 유한 체적법 기본 도구
# ==========================================
def minmod(a, b):
    if a * b <= 0.0: return 0.0
    return math.copysign(min(abs(a), abs(b)), a)

def reconstruct_plm(U, theta=1.5):
    N = U.shape[0]
    UL, UR = np.zeros((N + 1, 3)), np.zeros((N + 1, 3))
    for i in range(1, N - 1):
        for k in range(3):
            dl = U[i, k] - U[i - 1, k]
            dr = U[i + 1, k] - U[i, k]
            dc = 0.5 * (U[i + 1, k] - U[i - 1, k])
            s = minmod(theta * dl, minmod(dc, theta * dr))
            UR[i, k] = U[i, k] - 0.5 * s
            UL[i, k] = U[i, k] + 0.5 * s
    
    UL[0, :], UR[0, :] = U[0, :], U[0, :]
    UL[N, :], UR[N, :] = U[N - 1, :], U[N - 1, :]
    for i in range(N - 1, 0, -1):
        UL[i, :] = UL[i - 1, :]
    return UL, UR

def compute_dt(U, dx, cfl, gamma):
    N = U.shape[0]
    amax = 0.0
    for i in range(N):
        rho, u, p = primitive_from_conservative(U[i], gamma)
        c = sound_speed(rho, p, gamma)
        amax = max(amax, abs(u) + c)
    return 1e-6 if amax < 1e-14 else cfl * dx / amax

# ==========================================
# 5. LLM 추상화: 토큰, 마스킹, 폴백 규칙
# ==========================================
CODEBOOK = ["llf", "hlle", "hllc"]

def evaluate_flux(token, U_L, U_R, gamma):
    if token == "llf": return flux_llf(U_L, U_R, gamma)
    if token == "hlle": return flux_hlle(U_L, U_R, gamma)
    if token == "hllc": return flux_hllc(U_L, U_R, gamma)
    raise ValueError(f"Unknown token: {token}")

def safe_token(U_L, U_R, dx, dt, token, gamma, eps=1e-12):
    """Eq (10) Safe-set test."""
    F_cand = evaluate_flux(token, U_L, U_R, gamma)
    FL = flux_euler(U_L, gamma)
    FR = flux_euler(U_R, gamma)
    lam = dt / dx
    UL_plus = U_L - lam * (F_cand - FL)
    UR_plus = U_R - lam * (FR - F_cand)
    return is_admissible(UL_plus, gamma, eps) and is_admissible(UR_plus, gamma, eps)

def get_safe_mask(U_L, U_R, dx, dt, gamma):
    """모든 토큰을 검사하여 안전 여부를 반환 (마스킹 통계용)"""
    return {tk: safe_token(U_L, U_R, dx, dt, tk, gamma) for tk in CODEBOOK}

def select_token_oracle(U_L, U_R, dx, dt, Fref, gamma):
    """오라클 모드: 안전한 토큰 중 참조 플럭스와의 L2 거리가 최소인 것 선택"""
    safe_dict = get_safe_mask(U_L, U_R, dx, dt, gamma)
    best_token = "llf"
    best_dist = float('inf')
    
    for tk in CODEBOOK:
        if safe_dict[tk]:
            dist = np.linalg.norm(evaluate_flux(tk, U_L, U_R, gamma) - Fref, ord=2)
            if dist < best_dist:
                best_dist = dist
                best_token = tk
                
    mask_rate = sum(1 for v in safe_dict.values() if not v) / len(CODEBOOK)
    fallback = 1 if best_token == "llf" else 0
    return best_token, mask_rate, fallback

def select_token_stub(U_L, U_R, dx, dt, gamma):
    """배포 모드: 오라클 없이 우선순위 규칙에 따라 선택 (HLLC > HLLE > LLF)"""
    safe_dict = get_safe_mask(U_L, U_R, dx, dt, gamma)
    mask_rate = sum(1 for v in safe_dict.values() if not v) / len(CODEBOOK)
    
    chosen = "llf" # Fallback
    if safe_dict["hllc"]: chosen = "hllc"
    elif safe_dict["hlle"]: chosen = "hlle"
    
    fallback = 1 if chosen == "llf" else 0
    return chosen, mask_rate, fallback

# ==========================================
# 6. 오라클을 위한 참조 데이터 프로젝터 (Eq 11)
# ==========================================
class RefFluxProjector1D:
    def __init__(self, ref_data, Ncoarse, gamma):
        self.gamma = gamma
        self.ref_times = ref_data["times"]
        self.xC = np.linspace(0.0, 1.0, Ncoarse)
        idx = np.clip(np.round(self.xC * (ref_data["x"].size - 1)).astype(int), 0, ref_data["x"].size - 1)
        
        self.U_coarse_snaps = [snap[idx].copy() for snap in ref_data["snapshots"]]
        self.Uref_last = self.U_coarse_snaps[-1].copy()

    def get_reference_flux(self, t):
        idx_right = np.searchsorted(self.ref_times, t)
        if idx_right == 0: U_interp = self.U_coarse_snaps[0]
        elif idx_right >= len(self.ref_times): U_interp = self.U_coarse_snaps[-1]
        else:
            idx_left = idx_right - 1
            tj = self.ref_times[idx_left]
            tjn = self.ref_times[idx_right]
            w = (t - tj) / (tjn - tj) if tjn > tj else 0.0
            U_interp = (1.0 - w) * self.U_coarse_snaps[idx_left] + w * self.U_coarse_snaps[idx_right]
            
        UL, UR = reconstruct_plm(U_interp)
        N = U_interp.shape[0]
        Fref = np.zeros((N + 1, 3))
        for i in range(1, N):
            Fref[i] = flux_hlle(positivity_scaling(UL[i], self.gamma), 
                                positivity_scaling(UR[i], self.gamma), self.gamma)
        return Fref

# ==========================================
# 7. 메인 솔버 루프 및 시뮬레이션
# ==========================================
def step_fv(U, dx, dt, gamma, t=0.0, mode="hlle", ref_projector=None):
    N = U.shape[0]
    Unew = U.copy()
    UL, UR = reconstruct_plm(U)
    Ffaces = np.zeros((N + 1, 3))
    
    # 통계 변수들
    tokens_used = []
    total_mask_rate = 0.0
    total_fallback = 0
    count_faces = 0
    
    Fref_all = ref_projector.get_reference_flux(t) if (mode == "cdcfd_oracle" and ref_projector) else None

    for i in range(1, N):
        ULf = positivity_scaling(UL[i].copy(), gamma)
        URf = positivity_scaling(UR[i].copy(), gamma)
        
        if mode in CODEBOOK:
            Ffaces[i] = evaluate_flux(mode, ULf, URf, gamma)
        elif mode == "cdcfd_oracle":
            tk, m_rate, fall = select_token_oracle(ULf, URf, dx, dt, Fref_all[i], gamma)
            Ffaces[i] = evaluate_flux(tk, ULf, URf, gamma)
            tokens_used.append(tk)
            total_mask_rate += m_rate
            total_fallback += fall
            count_faces += 1
        elif mode == "cdcfd_stub":
            tk, m_rate, fall = select_token_stub(ULf, URf, dx, dt, gamma)
            Ffaces[i] = evaluate_flux(tk, ULf, URf, gamma)
            tokens_used.append(tk)
            total_mask_rate += m_rate
            total_fallback += fall
            count_faces += 1

    for i in range(1, N - 1):
        Unew[i] = U[i] - (dt / dx) * (Ffaces[i + 1] - Ffaces[i])
        Unew[i] = positivity_scaling(Unew[i], gamma)
    Unew[0], Unew[-1] = Unew[1], Unew[-2]
    
    avg_mask = total_mask_rate / count_faces if count_faces > 0 else 0
    avg_fall = total_fallback / count_faces if count_faces > 0 else 0
    
    return Unew, tokens_used, avg_mask, avg_fall

def init_shock_tube(task, x, gamma):
    U = np.zeros((x.size, 3))
    if task == "sod":
        rhoL, uL, pL, rhoR, uR, pR = 1.0, 0.0, 1.0, 0.125, 0.0, 0.1
    elif task == "lax":
        rhoL, uL, pL, rhoR, uR, pR = 0.445, 0.698, 3.528, 0.5, 0.0, 0.571
    
    for i, xi in enumerate(x):
        if xi < 0.5: U[i] = conservative_from_primitive(rhoL, uL, pL, gamma)
        else: U[i] = conservative_from_primitive(rhoR, uR, pR, gamma)
    return U

def compute_errors(U, Uref, gamma):
    rho = U[:, 0]
    rhoref = Uref[:, 0]
    p = np.array([primitive_from_conservative(u, gamma)[2] for u in U])
    pref = np.array([primitive_from_conservative(u, gamma)[2] for u in Uref])
    
    l1_rho = float(np.mean(np.abs(rho - rhoref)))
    l1_p = float(np.mean(np.abs(p - pref)))
    tv_rho = float(np.sum(np.abs(np.diff(rho))))
    neg = sum(1 for u in U if not is_admissible(u, gamma))
    return {"l1_rho": l1_rho, "l1_p": l1_p, "tv_rho": tv_rho, "neg_rate": 100.0 * neg / len(U)}

def run_reference(task, Nref, T, gamma, cfl):
    x = np.linspace(0.0, 1.0, Nref)
    dx = x[1] - x[0]
    U = init_shock_tube(task, x, gamma)
    t = 0.0
    snapshots, times = [U.copy()], [t]
    
    while t < T - 1e-15:
        dt = min(compute_dt(U, dx, cfl, gamma), T - t)
        U, _, _, _ = step_fv(U, dx, dt, gamma, mode="hlle")
        t += dt
        snapshots.append(U.copy())
        times.append(t)
    return {"x": x, "dx": dx, "T": T, "snapshots": snapshots, "times": np.array(times)}

def run_method(task, mode, N, T, gamma, cfl, ref_projector=None):
    x = np.linspace(0.0, 1.0, N)
    dx = x[1] - x[0]
    U = init_shock_tube(task, x, gamma)
    t = 0.0
    
    Uref_last = ref_projector.Uref_last if ref_projector else U.copy()
    
    err_t, times, mask_stats, fall_stats = [], [], [], []
    token_hist = []  # Token Map(Fig 3)을 위한 기록 리스트 추가
    
    start = time.time()
    steps = 0
    
    while t < T - 1e-15:
        dt = min(compute_dt(U, dx, cfl, gamma), T - t)
        U, tokens_used, mask_r, fall_r = step_fv(U, dx, dt, gamma, t=t, mode=mode, ref_projector=ref_projector)
        t += dt
        steps += 1
        
        metrics = compute_errors(U, Uref_last, gamma)
        err_t.append(metrics["l1_rho"])
        times.append(t)
        
        if mode.startswith("cdcfd"):
            mask_stats.append(mask_r)
            fall_stats.append(fall_r)
            token_hist.append(tokens_used) # 매 스텝 선택된 토큰 저장
            
    ms_per_step = 1000.0 * (time.time() - start) / max(steps, 1)
    return {"times": np.array(times), "err_t": np.array(err_t), 
            "mask_stats": np.array(mask_stats), "fall_stats": np.array(fall_stats),
            "token_hist": token_hist, # 결과 딕셔너리에 추가
            "ms_per_step": ms_per_step, "final": compute_errors(U, Uref_last, gamma),
            "U": U, "x": x
            }

# ==========================================
# 8. 플로팅 및 파일 쓰기 (논문 형식 대응 - Error-proof 버전)
# ==========================================
import traceback
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 8. 플로팅 및 파일 쓰기 (디버깅 강화 버전)
# ==========================================

def plot_fig1_rollout(results, outpath):
    """Fig 1: 시간에 따른 밀도 오차 (L1 Error) - 디버깅 포함"""
    print("\n[디버깅] Fig 1 (Rollout Error) 그리기 시작...")
    try:
        plt.figure(figsize=(7, 5))
        for k, label in [("hlle_sod", "HLLE (Sod)"), ("cdcfd_oracle_sod", "CD-CFD oracle (Sod)"),
                         ("hlle_lax", "HLLE (Lax)"), ("cdcfd_oracle_lax", "CD-CFD oracle (Lax)")]:
            if k not in results:
                print(f"  -> [경고] '{k}' 키가 results 딕셔너리에 없습니다.")
                continue
                
            times = np.array(results[k]["times"])
            err_t = np.array(results[k]["err_t"])
            print(f"  -> '{k}' 데이터: times shape={times.shape}, err_t shape={err_t.shape}")
            
            if err_t.ndim > 1: 
                err_t = err_t[:, 0]
                print(f"  -> '{k}' err_t가 2차원이라 첫 번째 열로 슬라이싱함. 새 shape={err_t.shape}")
                
            plt.plot(times, err_t, label=label)
            
        plt.xlabel("Time (s)")
        plt.ylabel("L1 error of density")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outpath)
        plt.close()
        print(f"[성공] Fig 1 저장 완료: {outpath}")
    except Exception as e:
        print(f"\n[에러 발생] Fig 1 그리기 실패!\n{traceback.format_exc()}")
        plt.close()

def plot_fig2_negativity(results, outpath):
    """Fig 2: 물리적 위반 비율 바 차트 - 디버깅 포함"""
    print("\n[디버깅] Fig 2 (Negativity Bar) 그리기 시작...")
    try:
        methods = ["llf", "hlle", "hllc", "cdcfd_oracle", "cdcfd_stub"]
        tasks = ["sod", "lax"]
        vals = []
        labels = []
        
        for task in tasks:
            for m in methods:
                k = f"{m}_{task}"
                if k not in results:
                    print(f"  -> [경고] '{k}' 키가 없습니다.")
                    continue
                val = results[k]["final"]["neg_rate"]
                vals.append(float(val))
                labels.append(f"{m}-{task}")
                print(f"  -> '{k}' neg_rate: {val}")

        plt.figure(figsize=(10, 5))
        x = np.arange(len(vals))
        plt.bar(x, vals, color='skyblue', edgecolor='black')
        plt.xticks(x, labels, rotation=45, ha="right")
        plt.ylabel("Negativity Rate (%)")
        plt.tight_layout()
        plt.savefig(outpath)
        plt.close()
        print(f"[성공] Fig 2 저장 완료: {outpath}")
    except Exception as e:
        print(f"\n[에러 발생] Fig 2 그리기 실패!\n{traceback.format_exc()}")
        plt.close()

def plot_fig3_token_map(results, outpath):
    """Fig 3: 오라클 모드(Sod)의 시간에 따른 토큰 선택 히트맵"""
    token_hist = results["cdcfd_oracle_sod"].get("token_hist", [])
    if not token_hist or len(token_hist) == 0: 
        print("  [경고] token_hist 데이터가 비어있어 Fig 3을 건너뜁니다.")
        return
    
    # 1. 문자열을 숫자로 매핑하기 위한 딕셔너리
    token_map = {"llf": 0, "hlle": 1, "hllc": 2}
    
    # 2. 아주 강력한 변환 로직 (공백 제거, 소문자 변환, 기본값 0 처리)
    numeric_hist = []
    for step in token_hist:
        numeric_step = []
        for tk in step:
            # 문자열로 강제 변환 후 앞뒤 공백을 없애고 소문자로 만듦
            tk_str = str(tk).strip().lower() 
            # 딕셔너리에 없으면 안전하게 0(llf)으로 매핑
            numeric_step.append(token_map.get(tk_str, 0)) 
        numeric_hist.append(numeric_step)
        
    # 3. numpy 배열로 만들 때 'dtype=float'을 강제하여 문자열 에러 원천 차단
    A = np.array([step[1:-1] for step in numeric_hist], dtype=float)
    
    # 4. 플로팅 시작
    plt.figure(figsize=(8, 6))
    plt.imshow(A.T, aspect="auto", origin="lower", cmap='viridis', vmin=0, vmax=2)
    plt.xlabel("Time Index")
    plt.ylabel("Face Index")
    
    cbar = plt.colorbar(ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(['LLF', 'HLLE', 'HLLC'])
    plt.title("Token Map (CD-CFD Oracle, Sod)")
    
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def plot_physical_state(results, task, outpath):
    """Fig 6, 7: 물리적 상태 (밀도, 압력) - 디버깅 포함"""
    print(f"\n[디버깅] Physical State ({task}) 그리기 시작...")
    try:
        key_hlle = f"hlle_{task}"
        if key_hlle not in results:
            print(f"  -> [실패] '{key_hlle}' 키가 results에 없습니다.")
            return
            
        x = np.array(results[key_hlle]["x"])
        print(f"  -> X축 격자 개수 (shape): {x.shape}")
        
        plt.figure(figsize=(12, 5))
        gamma = 1.4
        
        # 1. 밀도 플롯
        plt.subplot(1, 2, 1)
        for m, label, style in [("hlle", "HLLE", "--"), ("cdcfd_oracle", "CD-CFD Oracle", "-")]:
            k = f"{m}_{task}"
            if k not in results: continue
            
            U = np.array(results[k]["U"])
            print(f"  -> '{k}' U 배열 shape: {U.shape}")
            plt.plot(x, U[:, 0], linestyle=style, label=label)
        plt.xlabel("Position (x)")
        plt.ylabel("Density (rho)")
        plt.legend()
        
        # 2. 압력 플롯
        plt.subplot(1, 2, 2)
        for m, label, style in [("hlle", "HLLE", "--"), ("cdcfd_oracle", "CD-CFD Oracle", "-")]:
            k = f"{m}_{task}"
            if k not in results: continue
            
            U = np.array(results[k]["U"])
            rho = np.maximum(U[:, 0], 1e-12) # 0으로 나누기 방지
            min_rho = np.min(U[:, 0])
            print(f"  -> '{k}' 압력 계산 중... 최소 밀도값: {min_rho}")
            
            u_vel = U[:, 1] / rho
            p = (gamma - 1.0) * (U[:, 2] - 0.5 * rho * u_vel**2)
            plt.plot(x, p, linestyle=style, label=label)
        plt.xlabel("Position (x)")
        plt.ylabel("Pressure (p)")
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(outpath)
        plt.close()
        print(f"[성공] Physical State 저장 완료: {outpath}")
    except Exception as e:
        print(f"\n[에러 발생] Physical State ({task}) 그리기 실패!\n{traceback.format_exc()}")
        plt.close()

def plot_fig4_tradeoff(results, outpath):
    """Fig 4: 정확도 vs 소산 상충관계"""
    plt.figure()
    for task in ["sod", "lax"]:
        for m in ["llf", "hlle", "hllc", "cdcfd_oracle", "cdcfd_stub"]:
            r = results[f"{m}_{task}"]["final"]
            plt.scatter(r["tv_rho"], r["l1_rho"], label=f"{m}-{task}")
    plt.xlabel("TV(rho) (dissipation proxy)")
    plt.ylabel("L1(rho) at final time")
    plt.legend(fontsize=7)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def plot_fig5_stats(results, outpath):
    """Fig 5: 시간에 따른 마스킹 비율 및 폴백 빈도 그래프 (KeyError 방지 적용)"""
    plt.figure(figsize=(10, 4))
    
    times = results["cdcfd_oracle_sod"]["times"]
    # get()을 사용하여 데이터가 없어도 에러 대신 0 배열을 반환하도록 방어
    mask_o = results["cdcfd_oracle_sod"].get("mask_stats", np.zeros_like(times))
    mask_s = results["cdcfd_stub_sod"].get("mask_stats", np.zeros_like(times))
    
    plt.subplot(1, 2, 1)
    if len(mask_o) > 0: plt.plot(times, mask_o, label="Oracle Sod")
    if len(mask_s) > 0: plt.plot(times, mask_s, label="Stub Sod")
    plt.xlabel("Time (s)")
    plt.ylabel("Masked-token Fraction")
    plt.title("Tokens Rejected by Safe-set")
    plt.legend()
    
    fall_o = results["cdcfd_oracle_sod"].get("fall_stats", np.zeros_like(times))
    fall_s = results["cdcfd_stub_sod"].get("fall_stats", np.zeros_like(times))
    
    plt.subplot(1, 2, 2)
    if len(fall_o) > 0: plt.plot(times, fall_o, label="Oracle Sod")
    if len(fall_s) > 0: plt.plot(times, fall_s, label="Stub Sod")
    plt.xlabel("Time (s)")
    plt.ylabel("Fallback Usage (LLF fraction)")
    plt.title("Fallback Token Usage")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def main():
    gamma, cfl = 1.4, 0.5
    T_sod, T_lax = 0.2, 0.14
    Nref, N = 4000, 400
    
    ensure_dir("figures_edited")
    ensure_dir("tables_edited")
    
    print("Running Reference (HLLE fine grid)...")
    ref_sod = run_reference("sod", Nref, T_sod, gamma, cfl)
    ref_lax = run_reference("lax", Nref, T_lax, gamma, cfl)
    
    proj_sod = RefFluxProjector1D(ref_sod, N, gamma)
    proj_lax = RefFluxProjector1D(ref_lax, N, gamma)
    
    results = {}
    methods = ["llf", "hlle", "hllc", "cdcfd_oracle", "cdcfd_stub"]
    
    print("Running 1D Methods...")
    for m in methods:
        results[f"{m}_sod"] = run_method("sod", m, N, T_sod, gamma, cfl, proj_sod)
        results[f"{m}_lax"] = run_method("lax", m, N, T_lax, gamma, cfl, proj_lax)
        print(f"  Completed: {m} (Sod: {results[f'{m}_sod']['ms_per_step']:.2f} ms/step, "
              f"Lax: {results[f'{m}_lax']['ms_per_step']:.2f} ms/step)")
              
    # LaTeX 파일 쓰기
    for k, res in results.items():
        write_tex_value(f"tables_edited/{k}_neg.tex", res["final"]["neg_rate"], "{:.2f}")
        write_tex_value(f"tables_edited/{k}_tv.tex", res["final"]["tv_rho"], "{:.6f}")
        write_tex_value(f"tables_edited/{k}_ms.tex", res["ms_per_step"], "{:.3f}")

    # 도표 생성
    plot_fig1_rollout(results, "figures_edited/fig1_rollout_error.pdf")
    plot_fig2_negativity(results, "figures_edited/fig2_negativity_blowup.pdf")
    plot_fig3_token_map(results, "figures_edited/fig3_token_map.pdf")
    plot_fig4_tradeoff(results, "figures_edited/fig4_tradeoff.pdf")
    plot_fig5_stats(results, "figures_edited/fig5_token_stats.pdf")
    plot_physical_state(results, "sod", "figures_edited/fig6_physical_state_sod.pdf")
    plot_physical_state(results, "lax", "figures_edited/fig7_physical_state_lax.pdf")
    
    print("\nAll done! ")
    send_discord_success("1D CD-CFD Execution Completed Successfully")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        error_trace = traceback.format_exc()
        
        print(f"\n{'='*80}")
        print("ERROR OCCURRED")
        print(f"{'='*80}")
        print(error_trace)
        
        send_discord_error(error_trace)
        raise
