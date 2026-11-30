from pathlib import Path
import sys
_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
import numpy as np
np.random.seed(30092026)
from src.TAEMethod import *
import time
import mpmath as mp

mp.mp.dps = 60  

def Z_sigma(sigma):
    inv = 1/(sigma*sigma)
    def integrand(x):
        return mp.e**( (2*inv)*x - (inv)*x**2 - (0.05*inv)*x**4 )
    return mp.quad(integrand, [-mp.inf, mp.inf])

def E_absX_sigma(sigma):
    inv = 1/(sigma*sigma)
    def num_integrand(x):
        return mp.fabs(x)*mp.e**( (2*inv)*x - (inv)*x**2 - (0.05*inv)*x**4 )
    Z = Z_sigma(sigma)
    num = mp.quad(num_integrand, [-mp.inf, mp.inf])
    return num / Z, Z

if __name__ == "__main__":
    sigma = 1/mp.sqrt(2)
    E_absX, Z_val = E_absX_sigma(sigma)
    print("sigma = 1/sqrt(2)")
    print("Z =", Z_val)
    print("E[|X|] =", E_absX)
gt= float(E_absX)




x0=0
K0 = 0.002
K1 = 0.68
K2 = 0.007
#alpha = -2.0
alpha = -2
Lphi = 1.0
phi = lambda x: abs(x)
cfg = MLMCConfig1D(M=2, L=0, N0=0, base_seed=2025, h0=0.5, l_param=2, p0=10)
x0 = 0.0
eps_list =[0.5,0.01,0.005,0.0025]
SEEDS = (31001, 32001, 33001, 497824, 290703, 390669, 540941, 784473, 855584, 739995, 41001, 42001, 43001, 44001, 45001, 46001, 47001, 48001, 49001, 50001)
runs = len(SEEDS)
noisy_alpha=1 
BASE_SEED_START = 666 

 
print("\n target_eps    est      |est-gt|      time(s)    T    L  N_total RUN")
print("-------------------------------------------------------------------------")

results_stats = []

for eps in eps_list:
 
    cfg = MLMCConfig1D(M=2, L=0, N0=0, base_seed=BASE_SEED_START, h0=0.5, l_param=2, p0=10)
    _, diag_init = mlmc_estimate_1d_paper(
        x0=x0, phi=phi, cfg=cfg, eps=eps, K0=K0, K1=K1, K2=K2, Lphi=Lphi, alpha=alpha,
    )
    
    T = diag_init['T']
    L = diag_init['L']
    N_total = diag_init['N_total']

    
    print(f"\n--- Starting {runs} runs for eps={eps:.5f} (T={T:.1f}, L={L:.0f}, N_total={N_total:.0f}) ---")
    

    est_list = []
    time_list = []
    
    for run_i in range(runs):
        current_cfg = MLMCConfig1D(M=2, L=0, N0=0, h0=0.5, l_param=2, p0=10, 
                                   base_seed=SEEDS[run_i])
        
        t0 = time.perf_counter()
        
        current_est, diag = mlmc_estimate_1d_paper_noisy(
                        x0=x0, phi=phi, cfg=current_cfg, eps=eps, 
            K0=K0, K1=K1, K2=K2, Lphi=Lphi, alpha=alpha, noisy_alpha=noisy_alpha)        
        dt = time.perf_counter() - t0
        current_err = abs(current_est - gt)
        
        est_list.append(current_est)
        time_list.append(dt)
        
        print(f" {eps:<7.5f}  {current_est:> .8f}  {current_err:> .6e}  "
              f"{dt:>7.3f}  {diag['T']:>4.1f}  {int(diag['L']):>2d}  {int(diag['N_total']):>7d} {run_i+1:>3d}")
    
    est_array = np.array(est_list)
    time_array = np.array(time_list)
    mean_time = np.mean(time_array)
    std_time = np.std(time_array)  
    
    RMSE = np.sqrt(np.mean((est_array-gt)**2))
    std_sol = np.std(est_array)
    


    print("\n-------------------------------------------------------------------------")
    print(f" STATS {eps:<7.5f} {RMSE:> .6e}  {std_sol:>.6e}"
          f"{mean_time:>7.3f} \u00B1 {std_time:>5.3f} ")
    print("-------------------------------------------------------------------------")
    results_stats.append((eps, RMSE,  std_sol, mean_time, std_time))
    
 