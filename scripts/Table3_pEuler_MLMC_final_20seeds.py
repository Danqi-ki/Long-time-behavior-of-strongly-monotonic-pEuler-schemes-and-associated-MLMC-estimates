from pathlib import Path
import sys
_root = Path(__file__).resolve().parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
import numpy as np
np.random.seed(30092026)
import mpmath as mp
from src.funcs_mlmc import *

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

from src.peuler_numerics import h_star

    
from src.peuler_numerics import h_sequence

from src.peuler_numerics import Tl_generator
    

from src.peuler_numerics import L_value
    
    
from src.peuler_numerics import Nl_generator
 


L = 1
alpha = 1/4
hbase = 1/2
h0 = 1/16   
print("chosen h0 (empirical) is ", h0)
c1, c2 = 0.317, 0.9
# c1, c2 = 1.4, 0.125
tao = 1.01
gamma = 0.5

beta = min(tao,2)
x0, arg_diff = 0, np.sqrt(1/2)
b0=1
noisy_alpha=1 
eps_list = [0.5,0.01,0.005,0.0025]
SEEDS = (31001, 32001, 33001, 497824, 290703, 390669, 540941, 784473, 855584, 739995, 41001, 42001, 43001, 44001, 45001, 46001, 47001, 48001, 49001, 50001)
runs = len(SEEDS)
base_seed = 5678

print("\n target_eps    est      |est-gt|      time(s)    K  N_total  RUN")
print("-------------------------------------------------------------------------")

results_stats = []
for eps in eps_list:
    

    K = L_value(eps, hbase, h0, c1, gamma)
    h_seq = h_sequence(hbase=hbase, h0=h0, K=K)
    T_seq = Tl_generator(h_seq=h_seq, L=L, alpha=alpha, tao=tao)
    N_seq = Nl_generator(epsilon=eps, c2=c2, h_seq=h_seq,beta=beta)
    N_total = int(np.sum(N_seq))

    print(f"\n--- Starting {runs} runs for eps={eps:.5f} (K={K}, N_total={N_total}) ---")
    

    est_list = []
    time_list = []
    
    for run_i in range(runs):
        np.random.seed(SEEDS[run_i])
        t0 = time.perf_counter()
        

        current_est = sampled_mlmc(
            x0, h_seq, T_seq, N_seq, alpha, L, b0,
            drift_original, noisy_alpha, arg_diff
        )
        
        dt = time.perf_counter() - t0
        current_err = float(np.abs(current_est - gt))
        
        est_list.append(current_est)
        time_list.append(dt)
        

        print(f" {eps:<7.5f}  {current_est:> .8f}  {current_err:> .6e}  "
              f"{dt:>7.3f}  {K:>2d}  {N_total:>7d}  {run_i+1:>3d}")
    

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