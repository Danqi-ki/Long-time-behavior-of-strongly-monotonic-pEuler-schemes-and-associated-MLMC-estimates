


# b(x)=1-x-0.1x^3

# σ = √(1/2)


import math
import numpy as np
from dataclasses import dataclass
from typing import Callable, Tuple, Optional, Dict, List




def drift(x: float) -> float:
    return 1.0 - x - 0.1 * (x**3)

def sigma(x: float) -> float:
    return (0.5)**0.5

def h_adaptive(x: float, h0: float = 1.0, l:int = 2, p0:int = 10) -> float:
    val = (1.0 + abs(drift(x))**2 + abs(x)**l)**2
    return h0 / val

def tame_sigma(Delta: float) -> float:
    s = sigma(0.0)
    return s / (1.0 + (Delta**0.5) * abs(s))




@dataclass
class TAEMLevel1D:
    M: int
    ell: int
    Delta: float
    h0: float = 1.0
    l_param:int = 2
    p0:int = 10
    def step_size(self, x: float) -> float:
        return h_adaptive(x, h0=self.h0, l=self.l_param, p0=self.p0) * self.Delta

def taem_coupled_sample_1d(T: float, x0: float, level_fine: TAEMLevel1D, level_coarse: Optional[TAEMLevel1D], rng: np.random.Generator) -> Tuple[float, Optional[float]]:
    t = 0.0
    xf = float(x0)
    xc = float(x0) if level_coarse is not None else None
    hf = level_fine.step_size(xf)
    tf_next = min(T, t + hf)
    bf = drift(xf)
    sf = tame_sigma(level_fine.Delta)
    if level_coarse is not None:
        hc = level_coarse.step_size(xc)
        tc_next = min(T, t + hc)
        bc = drift(xc)
        sc = tame_sigma(level_coarse.Delta)
    while t < T - 1e-15:
        t_next = tf_next if (level_coarse is None) else min(tf_next, tc_next)
        dt = t_next - t
        dW = rng.normal(loc=0.0, scale=math.sqrt(dt)) if dt > 0 else 0.0
        xf = xf + bf * dt + sf * dW
        if abs(t_next - tf_next) < 1e-14:
            hf = level_fine.step_size(xf)
            tf_next = min(T, t_next + hf)
            bf = drift(xf)
            sf = tame_sigma(level_fine.Delta)
        if level_coarse is not None:
            xc = xc + bc * dt + sc * dW
            if abs(t_next - tc_next) < 1e-14:
                hc = level_coarse.step_size(xc)
                tc_next = min(T, t_next + hc)
                bc = drift(xc)
                sc = tame_sigma(level_coarse.Delta)
        t = t_next
    return xf, xc

@dataclass
class MLMCConfig1D:
    M: int = 2
    L: int = 4
    N0: int = 1024
    base_seed: int = 12345
    h0: float = 1.0
    l_param:int = 2
    p0:int = 10




        
        
        
### Layer 
def paper_params_for_mlmc(
    eps: float,
    M: int,
    K0: float,
    K1: float,
    K2: float,
    Lphi: float,
    alpha: float,    
):
    if eps <= 0:
        raise ValueError("eps >0")
    if M < 2:
        raise ValueError("M  >= 2")
    if alpha >= 0:
        raise ValueError(" alpha  < 0")

 
    ln = math.log

 
    L = math.ceil( (2*abs(ln(eps)) + ln(6.0*K0*(Lphi**2))) / ln(M) )
    L = max(1, L)  

    T =  (1.0/(-Lphi)) * ln( (eps**2) / (6.0*(K1**2)))
    T = max(1e-2, T)  
    
  #  T = math.ceil( (1.0/(-Lphi)) * ln( (eps**2) / (6.0*(K1**2)) ) )
  #  T = max(1, T)  

 
    Ns = np.array([
        math.ceil( (3.0*K2*(L+1)) / ( (eps**2) * (M**ell) ) )
        for ell in range(L+1)
    ], dtype=int)
    Ns = np.maximum(Ns, 2)  

    return T, L, Ns




################################### MLMC and MC without noisy#################
def mlmc_estimate_1d_paper(
    x0: float,
    phi,
    cfg,                
    eps: float,
    K0: float, K1: float, K2: float,
    Lphi: float,
    alpha: float,
):
 
    T, L, Ns = paper_params_for_mlmc(
        eps=eps, M=cfg.M, K0=K0, K1=K1, K2=K2, Lphi=Lphi, alpha=alpha
    )

    rng_master = np.random.default_rng(cfg.base_seed)

 
    lev0 = TAEMLevel1D(M=cfg.M, ell=0, Delta=cfg.M**0, h0=cfg.h0, l_param=cfg.l_param, p0=cfg.p0)
    y0_vals = []
    for _ in range(Ns[0]):
        rng = np.random.default_rng(rng_master.integers(0, 2**63-1))
        xf, _ = taem_coupled_sample_1d(T, x0, lev0, None, rng)
        y0_vals.append(phi(xf))
    est = float(np.mean(y0_vals))

 
    for ell in range(1, L+1):
        lev_f = TAEMLevel1D(M=cfg.M, ell=ell,   Delta=cfg.M**(-ell),   h0=cfg.h0, l_param=cfg.l_param, p0=cfg.p0)
        lev_c = TAEMLevel1D(M=cfg.M, ell=ell-1, Delta=cfg.M**(-(ell-1)), h0=cfg.h0, l_param=cfg.l_param, p0=cfg.p0)
        diffs = []
        for _ in range(Ns[ell]):
            rng = np.random.default_rng(rng_master.integers(0, 2**63-1))
            xf, xc = taem_coupled_sample_1d(T, x0, lev_f, lev_c, rng)
            diffs.append(phi(xf) - phi(xc))
        est += float(np.mean(diffs))

    diag = {
        "T": float(T),
        "L": float(L),
        "Ns_json": ",".join(str(int(v)) for v in Ns),
        "N_total": float(int(Ns.sum())),
        "M": float(cfg.M),
    }
    return est, diag

def MC_N_generator(eps,c5):
    
    return int(c5*2/eps**2)+1

def slmc_estimate_1d(
    x0: float,
    phi,
    cfg,
    eps: float,
    K0: float, K1: float, K2: float,
    Lphi: float,
    alpha: float,
    c5
):
    T, L, Ns_mlmc = paper_params_for_mlmc(
        eps=eps, M=cfg.M, K0=K0, K1=K1, K2=K2, Lphi=Lphi, alpha=alpha
    )
    print("T is", T)
    

    N_samples = MC_N_generator(eps=eps,c5=c5) 
    print("N is", N_samples)

    rng_master = np.random.default_rng(cfg.base_seed)


    lev_final = TAEMLevel1D(M=cfg.M, ell=L, Delta=cfg.M**(-L), h0=cfg.h0, l_param=cfg.l_param, p0=cfg.p0)

    y_vals = []
    for _ in range(N_samples):
        rng = np.random.default_rng(rng_master.integers(0, 2**63 - 1))
        
        xf, _ = taem_coupled_sample_1d(T, x0, lev_final, None, rng)
        y_vals.append(phi(xf))
        
    est = float(np.mean(y_vals))

    diag = {
        "T": float(T),
        "N_SLMC": float(N_samples),
        "M": float(cfg.M),
    }
    return est, diag



################## MLMC and Mc with a noisy drift 
import random
def taem_coupled_sample_1d_noisy_drift(
    T: float, 
    x0: float, 
    level_fine: TAEMLevel1D, 
    level_coarse: Optional[TAEMLevel1D], 
    rng: np.random.Generator,
    h_ref: float,               
    noisy_alpha: float ,
) -> Tuple[float, Optional[float]]:
    
    def get_noisy_drift(x: float, rng: np.random.Generator) -> float:
        noise_term = h_ref**(noisy_alpha/2) * rng.standard_normal()
        return drift(x) + noise_term
    
    t = 0.0
    xf = float(x0)
    xc = float(x0) if level_coarse is not None else None
    
    hf = level_fine.step_size(xf)
    tf_next = min(T, t + hf)
    bf = get_noisy_drift(xf, rng)
    sf = tame_sigma(level_fine.Delta)
    
    if level_coarse is not None:
        hc = level_coarse.step_size(xc)
        tc_next = min(T, t + hc)
        bc = get_noisy_drift(xc, rng)
        sc = tame_sigma(level_coarse.Delta)
        
    while t < T - 1e-15:
        t_next = tf_next if (level_coarse is None) else min(tf_next, tc_next)
        dt = t_next - t
        
        dW = rng.normal(loc=0.0, scale=math.sqrt(dt)) if dt > 0 else 0.0 
        
        xf = xf + bf * dt + sf * dW
        
        if abs(t_next - tf_next) < 1e-14:
            hf = level_fine.step_size(xf)
            tf_next = min(T, t_next + hf)
            bf = get_noisy_drift(xf, rng)
            sf = tame_sigma(level_fine.Delta)
            
        if level_coarse is not None:
            xc = xc + bc * dt + sc * dW
            if abs(t_next - tc_next) < 1e-14:
                hc = level_coarse.step_size(xc)
                tc_next = min(T, t_next + hc)
                bc = get_noisy_drift(xc, rng)
                sc = tame_sigma(level_coarse.Delta)
                
        t = t_next
        
    return xf, xc




def mlmc_estimate_1d_paper_noisy(
    x0: float,
    phi,
    cfg,
    eps: float,
    K0: float, K1: float, K2: float,
    Lphi: float,
    alpha: float,
    noisy_alpha: float      
):
    # 1. Determine MLMC parameters (T, L, Ns)
    T, L, Ns = paper_params_for_mlmc(
        eps=eps, M=cfg.M, K0=K0, K1=K1, K2=K2, Lphi=Lphi, alpha=alpha
    )

    rng_master = np.random.default_rng(cfg.base_seed)
    h_ref = cfg.h0* cfg.M ** (-L)
    
    
    # 2. Level 0 (MC Estimate)
    lev0 = TAEMLevel1D(M=cfg.M, ell=0, Delta=cfg.M**0, h0=cfg.h0, l_param=cfg.l_param, p0=cfg.p0)
    y0_vals = []
    for _ in range(Ns[0]):
        rng = np.random.default_rng(rng_master.integers(0, 2**63-1))
        # Call the noisy coupled sampler for the single layer
        xf, _ = taem_coupled_sample_1d_noisy_drift(T, x0, lev0, None, rng, h_ref, noisy_alpha)
        y0_vals.append(phi(xf))
    est = float(np.mean(y0_vals))

    
    # 3. Levels 1 to L (MLMC Correction Sum)
    for ell in range(1, L+1):
        lev_f = TAEMLevel1D(M=cfg.M, ell=ell, Delta=cfg.M**(-ell), h0=cfg.h0, l_param=cfg.l_param, p0=cfg.p0)
        lev_c = TAEMLevel1D(M=cfg.M, ell=ell-1, Delta=cfg.M**(-(ell-1)), h0=cfg.h0, l_param=cfg.l_param, p0=cfg.p0)
        diffs = []
        for _ in range(Ns[ell]):
            rng = np.random.default_rng(rng_master.integers(0, 2**63-1))
            # Call the noisy coupled sampler for the difference
            xf, xc = taem_coupled_sample_1d_noisy_drift(T, x0, lev_f, lev_c, rng, h_ref, noisy_alpha)
            diffs.append(phi(xf) - phi(xc))
        est += float(np.mean(diffs))

    # 4.Output)
    diag = {
        "T": float(T),
        "L": float(L),
        "Ns_json": ",".join(str(int(v)) for v in Ns),
        "N_total": float(int(Ns.sum())),
        "M": float(cfg.M),
        "h_ref_used": float(h_ref)
    }
    return est, diag



def slmc_estimate_1d_noisy(
    x0: float,
    phi,
    cfg,
    eps: float,
    K0: float, K1: float, K2: float,
    Lphi: float,
    alpha: float,
    c5,
    noisy_alpha
):
    T, L, Ns_mlmc = paper_params_for_mlmc(
        eps=eps, M=cfg.M, K0=K0, K1=K1, K2=K2, Lphi=Lphi, alpha=alpha
    )
    print("T is", T)
    

    N_samples = MC_N_generator(eps=eps,c5=c5) 
    print("N is", N_samples)

    rng_master = np.random.default_rng(cfg.base_seed)

    lev_final = TAEMLevel1D(M=cfg.M, ell=L, Delta=cfg.M**(-L), h0=cfg.h0, l_param=cfg.l_param, p0=cfg.p0)
    h_ref = cfg.h0* cfg.M ** (-L)
    y_vals = []
    for _ in range(N_samples):
        rng = np.random.default_rng(rng_master.integers(0, 2**63 - 1))
        
        xf,_= taem_coupled_sample_1d_noisy_drift(T, x0, lev_final, None, rng, h_ref, noisy_alpha)
        y_vals.append(phi(xf))
        
    est = float(np.mean(y_vals))

    diag = {
        "T": float(T),
        "N_SLMC": float(N_samples),
        "M": float(cfg.M),
    }
    return est, diag



def taem_variance_comp_full(
    x0: float, 
    T: float, 
    L_max: int,          
    N_copy: int,         
    cfg: 'MLMCConfig1D', 
    g: Callable[[float], float]  
) -> Tuple[np.ndarray, np.ndarray]:
    
 
    levels = list(range(L_max + 1))
    num_level = L_max + 1 
    M = cfg.M
    h0 = cfg.h0
    l_param = cfg.l_param
    p0 = cfg.p0
    
    rng_master = np.random.default_rng(cfg.base_seed)
    
 
    a = np.zeros(num_level)
    
 
    b_diff = np.zeros(num_level - 1)

 
    
    print("--- 1. Computing Single-Level Variances Var[g(P_i)] ---")
    
    for i in levels:
        ell = i
        lev_i = TAEMLevel1D(M=M, ell=ell, Delta=M**(-ell), h0=h0, l_param=l_param, p0=p0)
        
        y_vals = []
        for _ in range(N_copy):
 
            rng = np.random.default_rng(rng_master.integers(0, 2**63 - 1))
 
            xf, _ = taem_coupled_sample_1d(T, x0, lev_i, None, rng)
            y_vals.append(g(xf))
        
        a[i] = np.var(y_vals)
        print(f"Variance of Level {ell} (a[{ell}]): {a[i]}")
    
    
     
    print("\n--- 2. Computing Difference Variances Var[g(P_i) - g(P_{i-1})] ---")
    
    for i in range(1, num_level):
        ell_f = i       
        ell_c = i - 1   

        lev_f = TAEMLevel1D(M=M, ell=ell_f, Delta=M**(-ell_f), h0=h0, l_param=l_param, p0=p0)
        lev_c = TAEMLevel1D(M=M, ell=ell_c, Delta=M**(-ell_c), h0=h0, l_param=l_param, p0=p0)

        diffs = []
        for _ in range(N_copy):
            rng = np.random.default_rng(rng_master.integers(0, 2**63 - 1))
            
 
            xf, xc = taem_coupled_sample_1d(T, x0, lev_f, lev_c, rng)
            
 
            diffs.append(g(xf) - g(xc))
            
        b_diff[i - 1] = np.var(diffs)
        print(f"Variance of the difference V_{ell_f} (b[{i-1}]): {b_diff[i - 1]}")
            
    return a, b_diff



################################ set up k0 k1 k2, parameter tuning################

def pilot_estimate_K2_K0(
    T_pilot: float,
    x0: float,
    phi,                  
    cfg: MLMCConfig1D,
    Lphi: float,          
    L_pilot: int = 3,     
    n_pilot: int = 500,   
    seed: int = 1234,
):
    rng_master = np.random.default_rng(seed)
    Ms = cfg.M
    vals_scaled = []

 
    for ell in range(1, L_pilot+1):
        diffs = []
        for _ in range(n_pilot):
            rng = np.random.default_rng(rng_master.integers(0, 2**63-1))
            lev_f = TAEMLevel1D(M=Ms, ell=ell,   Delta=Ms**(-ell),     h0=cfg.h0, l_param=cfg.l_param, p0=cfg.p0)
            lev_c = TAEMLevel1D(M=Ms, ell=ell-1, Delta=Ms**(-(ell-1)), h0=cfg.h0, l_param=cfg.l_param, p0=cfg.p0)
            xf, xc = taem_coupled_sample_1d(T_pilot, x0, lev_f, lev_c, rng)
            diffs.append(phi(xf) - phi(xc))
        var_l = float(np.var(diffs, ddof=1)) if len(diffs) > 1 else 0.0
        vals_scaled.append(var_l * (Ms**ell))

    K2_hat = float(np.median(vals_scaled))
    K2_hat = max(K2_hat, 1e-12)   
    K0_hat = K2_hat / (2.0 * (Lphi**2) * (1.0 + Ms))
    return K2_hat, K0_hat
        
def simulate_single_level_1d(T, x0, ell, cfg, rng):
    
    Delta = 1.0 / (cfg.M ** ell)
    lev = TAEMLevel1D(M=cfg.M, ell=ell, Delta=Delta, h0=cfg.h0, l_param=cfg.l_param, p0=cfg.p0)
    xf, _ = taem_coupled_sample_1d(T, x0, lev, None, rng)
    return xf

def pilot_estimate_K1(
    alpha: float,           
    x0: float,
    phi,                     
    cfg: MLMCConfig1D,
    Lphi: float,             
    L_fine: int = 4,         
    n_long: int = 500,       
    T_burn: float = 20.0,    
    t_grid = (2.0, 4.0, 6.0, 8.0, 10.0),   
    n_short: int = 500,      
    seed: int = 5678,
    pi_hat: Optional[float] = None,    
):
    Ms = cfg.M
    rng_master = np.random.default_rng(seed)

    if pi_hat is None:
        vals_pi = []
        for _ in range(n_long):
            rng = np.random.default_rng(rng_master.integers(0, 2**63-1))
            xT = simulate_single_level_1d(T_burn, x0, L_fine, cfg, rng)
            vals_pi.append(phi(xT))
        pi_hat = float(np.mean(vals_pi))


    K1_candidates = []
    for t in t_grid:
        vals_t = []
        for _ in range(n_short):
            rng = np.random.default_rng(rng_master.integers(0, 2**63-1))
            xT = simulate_single_level_1d(t, x0, L_fine, cfg, rng)
            vals_t.append(phi(xT))
        bias_t = abs(float(np.mean(vals_t)) - pi_hat)
        K1_t = bias_t * math.exp(-alpha * t/2)
        K1_candidates.append(K1_t)

    K1_hat = max(K1_candidates)
    K1_hat = max(K1_hat, 1e-12)
    return K1_hat, {"pi_hat": pi_hat, "K1_candidates": K1_candidates}

def auto_paper_params_and_run(
    eps: float,
    x0: float,
    phi,                  
    cfg: MLMCConfig1D,

    Lphi: float = 1.0,         
    alpha: float = -2.0,        
    T_pilot: float = 5.0,
    L_pilot: int = 3,
    n_pilot: int = 200,
    L_fine_for_K1: int = 4,
    T_burn_for_K1: float = 20.0,
    n_long: int = 400,
    n_short: int = 400,
    seedK2: int = 1234,
    seedK1: int = 5678,
    pi_hat: Optional[float] = None,
):

    K2_hat, K0_hat = pilot_estimate_K2_K0(
        T_pilot=T_pilot, x0=x0, phi=phi, cfg=cfg,
        Lphi=Lphi, L_pilot=L_pilot, n_pilot=n_pilot, seed=seedK2
    )

    K1_hat, infoK1 = pilot_estimate_K1(
        alpha=alpha, x0=x0, phi=phi, cfg=cfg, Lphi=Lphi,
        L_fine=L_fine_for_K1, n_long=n_long,
        T_burn=T_burn_for_K1, n_short=n_short, seed=seedK1, pi_hat= pi_hat
    )

    T, L, Ns = paper_params_for_mlmc(
        eps=eps, M=cfg.M, K0=K0_hat, K1=K1_hat, K2=K2_hat, Lphi=Lphi, alpha=alpha
    )
    est, diag = mlmc_estimate_1d_paper(
        x0=x0, phi=phi, cfg=cfg, eps=eps,
        K0=K0_hat, K1=K1_hat, K2=K2_hat, Lphi=Lphi, alpha=alpha
    )

    diag.update({
        "K0_hat": K0_hat, "K1_hat": K1_hat, "K2_hat": K2_hat,
        "alpha": alpha, "Lphi": Lphi,
        "pilot_T": T_pilot, "pilot_L": L_pilot, "pilot_n": n_pilot,
        "K1_info": infoK1,
    })
    return est, diag



def run_quick_demo_1d_paper(
    phi: str = "x",
    eps: float = 0.2,
    M: int = 2,
    seed: int = 2025,
    K0: float = 1.0,
    K1: float = 1.0,
    K2: float = 1.0,
    Lphi: float = 1.0,
    alpha: float = -1.0,  
):
    phi_fn = (lambda x: x) if phi == "x" else (lambda x: x*x)
    cfg = MLMCConfig1D(M=M, L=0, N0=0, base_seed=seed, h0=1.0, l_param=2, p0=10)
    x0 = 0.0
    return mlmc_estimate_1d_paper(
        x0=x0, phi=phi_fn, cfg=cfg, eps=eps,
        K0=K0, K1=K1, K2=K2, Lphi=Lphi, alpha=alpha
    )

