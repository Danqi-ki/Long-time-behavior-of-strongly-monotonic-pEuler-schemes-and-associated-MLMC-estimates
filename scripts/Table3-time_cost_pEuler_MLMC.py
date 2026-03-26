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

def h_star(L,alpha):
    
    power=1/(1-2*alpha)
    return (2**(int(np.log2(min((L/4)**power,1/L)))))**2   

    
def h_sequence(hbase,h0,K):

    return [h0*(hbase**k) for k in np.arange(0,K)]

def Tl_generator( h_seq, L,alpha,tao):
    
    num_level=len(h_seq)   
    power=1/(1-2*alpha)
    h_bar = (L/(4*(L+1)**2))**power
    
    return [tao/(2*L)*(k*np.log(2)-np.log(h_bar)) for k in np.arange(num_level)]
    

def L_value(epsilon, hbase,h0,c1, gamma):
    
    M=1/hbase 
    return max(int(np.ceil(np.log(np.sqrt(2)*c1*(epsilon)**(-1)*(h0**gamma))*gamma**(-1)* (np.log(M)**(-1)))),2)
    
    
def Nl_generator(epsilon, c2, h_seq, beta):
    
    K=len(h_seq)

    return [int(2*(epsilon**(-2))*c2*(1-2**(-(beta-1)/2))**(-1)*h_seq[k]**((beta+1)/2)) for k in np.arange(K)]
 
### p-MLMC with noisy 

L = 1
alpha = 1/4
hbase = 1/2
h0 = 1/16   
print("h_star is ", h0)
c1, c2 = 0.317, 0.35
# c1, c2 = 1.4, 0.125
tao = 1.01
gamma = 0.5

beta = min(tao,2)
x0, arg_diff = 0, np.sqrt(1/2)
b0=1
noisy_alpha=1 
eps_list = [0.5,0.01,0.005,0.0025]
runs = 20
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
        np.random.seed(base_seed + run_i)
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