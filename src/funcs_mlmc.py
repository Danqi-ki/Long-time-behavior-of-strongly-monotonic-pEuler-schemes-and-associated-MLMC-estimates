import numpy as np
import time
import matplotlib.pyplot as plt
from sympy import symbols, solve, Abs
from scipy import optimize

# # # # # # # # # # # # # # # # # ## Euler Polygonal  # # # # # # # # # # # # # # # # # # # # # # # # # # # 
# def compute_sn(n, alpha,drift_function):
#     x = symbols('x', real=True)
#     fx = drift_function(x)
#     #expr = Abs(fx) - n**alpha
#     expr1 = fx - n**alpha
#     sol1 = solve(expr1)
#     sol1 = np.min(np.abs(sol1))

#     expr2 = -fx - n**alpha
#     sol2 = solve(expr2)
#     sol2 = np.min(np.abs(sol2))

#     return np.minimum(sol1, sol2)

def compute_sn(n, alpha, L, b0,drift_original,lb=1):
    
    def error(x):
        
        return b0-drift_original(x)-L*x-n**alpha
    
    assert error(lb)<0
    
    for i in range(4,20):
        if error(2**i)>0:
            ub=2**i   
            break
    return optimize.brentq(error,lb,ub)    

def compute_sn_noisy(n, alpha, L, b0,drift_original,initial):
    
    def error(x):
        
        return b0-drift_original(x)-L*x-n**alpha

    return optimize.newton(error,initial)  


def compute_bn(x, h,sn, alpha, L, b0,drift_original):
    x = np.array(x)
    absx = np.abs(x)   
    
    conditions = [absx<=sn -1, ((absx > sn - 1) & (absx < sn))]
    choices = [1, sn-absx]
    tnx = np.select(conditions, choices, default=0)
    
    fx = b0-drift_original(x)-L*x
    
    conditions = [((absx > sn - 2) & (absx < sn-1)), (absx >= sn-1)]
    choices = [absx - sn + 2, 1]
    rnx = np.select(conditions, choices, default=0)
    
    fnx = tnx  * fx + np.power(h, -alpha) * rnx * x
    bnx = b0 - L * x - fnx
    
    return bnx

# def drift1(x):
#     return 0.1 * np.power(x, 3) - 0.1 * x  # f(x)

def drift_original(x):
    
    return 1-0.1 * np.power(x, 3) -  x # b(x)


def Tamed_drift_original(x, drift_original, h):
    
    return  drift_original(x)/ (1 + h*(np.power(x,2)))    # b(x)

def EulerPoly_onestep_addtive(x, h,sn, alpha, L, b0,drift_original, arg_diff, xi):
    
    
    return x+compute_bn(x, h,sn, alpha, L, b0,drift_original)*h+arg_diff*xi*np.sqrt(h)



def EulerPoly_full_additive(x0, h,T, N_copy, sn, alpha, L, b0,drift_original, arg_diff):
    
    N_iter=int(T/h)
    
    xi_matrix=np.random.standard_normal(size=(N_copy,N_iter))
    
    output=np.zeros(N_copy)+x0
    
    for i in range(N_iter):
        
        output=EulerPoly_onestep_addtive(output, h,sn, alpha, L, b0,drift_original,
                                         arg_diff, xi_matrix[:,i])
    
    return output


# # # # # # # # # # # # # # # # # ## MLMC  # # # # # # # # # # # # # # # # # # # # # # # # # # # 
def EulerPoly_coupling_full_additive(x0,y0, h_c, T, N_copy, sn_f, sn_c, alpha, L, b0,drift_original, arg_diff):
    
    assert len(x0)==N_copy
    
    N_iter=int(T/h_c)
    
    xi_matrix=np.random.standard_normal(size=(N_copy,N_iter*2))
    xi_cmatrix=(xi_matrix[:,1::2]+xi_matrix[:,::2])/np.sqrt(2)
    
    output_f=np.zeros(N_copy)+x0
    output_c=np.zeros(N_copy)+y0
    
    for i in range(N_iter):
        
        output_c=EulerPoly_onestep_addtive(output_c,h_c,
                                           sn_c, alpha, L, b0,drift_original, 
                                           arg_diff, xi_cmatrix[:,i])
        
        output_f=EulerPoly_onestep_addtive(output_f,h_c/2,
                                           sn_f, alpha, L, b0,drift_original,
                                           arg_diff, xi_matrix[:,2*i])
        
        output_f=EulerPoly_onestep_addtive(output_f,h_c/2,
                                           sn_f, alpha, L, b0,drift_original, 
                                           arg_diff, xi_matrix[:,2*i+1])
    
    return output_c, output_f


def g(x_seq):
    
    return np.abs(x_seq)

 

def mlmc_frame(x0, h_seq,T_seq,N_seq,alpha, L, b0,drift_original,arg_diff):
    
    num_level=len(h_seq)
    
    Y=0
    
    for i in range(num_level):
        

        sh_seq=[compute_sn(int(1/h_seq[i]), alpha,L, b0,drift_original) for i in range(num_level)]    
        
        
        if i==0:
            Y+=np.mean(g(EulerPoly_full_additive(x0, h_seq[i],T_seq[i], N_seq[i],
                                             sh_seq[i], alpha, L, b0,drift_original,
                                             arg_diff)))
            print("Level", i, Y, "\n")
        else:
            x0_f=EulerPoly_full_additive(x0,h_seq[i], T_seq[i]-T_seq[i-1],N_seq[i],
                                         sh_seq[i], alpha, L, b0,drift_original,
                                         arg_diff)
            
            x_c,x_f=EulerPoly_coupling_full_additive(x0_f,x0, h_seq[i-1],T_seq[i-1], N_seq[i],
                                                     sh_seq[i], sh_seq[i-1], alpha, L, b0,drift_original,
                                                     arg_diff)
            
            Y+=np.mean(g(x_f)-g(x_c))
            
            print("Level", i, Y, "\n")
            
    return Y  

def mc_frame(x0, h,T,N_copy, alpha, L, b0,drift_original,arg_diff):
    

    sn = compute_sn(int(1/h), alpha, L, b0,drift_original)
    
    return np.mean(g(EulerPoly_full_additive(x0, 
                                             h,
                                             T,
                                             N_copy,
                                             sn,
                                             alpha,
                                             L,
                                             b0,
                                             drift_original,
                                             arg_diff)))   

# # # # # # # # # # # # # # # # # ## True Sols # # # # # # # # # # # # # # # # # # # # # # # # # # # 

def Euler_onestep_addtive(x,h, drift_original, arg_diff, xi):
    
    return x+drift_original(x)*h+arg_diff*xi*np.sqrt(h)

def Tamed_Euler_onestep_addtive(x,h, drift_original, arg_diff, xi, Tamed_drift_original):
    
    return x+Tamed_drift_original(x, drift_original, h)*h+arg_diff*xi*np.sqrt(h)


def Euler_full_additive(x0, h, T, N_copy, drift_original, arg_diff):
    
    N_iter=int(T/h)
    
    xi_matrix=np.random.standard_normal(size=(N_copy,N_iter))
    
    output=np.zeros(N_copy)+x0
    
    for i in range(N_iter):
        
        output=Euler_onestep_addtive(output,h, drift_original, arg_diff, xi_matrix[:,i])
    
    return output


def Tamed_Euler_full_additive(x0, h, T, N_copy, drift_original, arg_diff):
    
    N_iter=int(T/h)
    
    xi_matrix=np.random.standard_normal(size=(N_copy,N_iter))
    
    output=np.zeros(N_copy)+x0
    
    for i in range(N_iter):
        
        output= Tamed_Euler_onestep_addtive(output,h, drift_original, arg_diff, xi_matrix[:,i], Tamed_drift_original)
    
    return output

def Euler_onestep_addtive_backward(x0,h, drift_original, arg_diff, xi):

    f=lambda x: x0+drift_original(x)*h-x+arg_diff*xi*np.sqrt(h)
        
    return optimize.newton(f,x0)


def Euler_full_additive_backward(x0,h, T, N_copy, drift_original, arg_diff):
    
    N_iter=int(T/h)
    
    xi_matrix=np.random.standard_normal(size=(N_copy,N_iter))
    
    output=np.zeros(N_copy)+x0
    
    for i in range(N_iter):
        
        output=Euler_onestep_addtive_backward(output,h, drift_original, arg_diff, xi_matrix[:,i])
    
    return output

def ground_truth(x0,h, T, N_copy, drift_original, arg_diff,backward=True):
    
    if backward:
        return np.mean(g(Euler_full_additive_backward(x0,h, T, N_copy, drift_original, arg_diff)))        
    else:    
        return np.mean(g(Euler_full_additive(x0,h, T, N_copy, drift_original, arg_diff)))

    
def ground_truth_DQ(x0,h, T, N_copy, drift_original, arg_diff, error_control = 1e-5, T_increment = 1, T_upper = 100, backward = True):
    
    current_error = 1e+5
    if backward:
        
        X_T0 = Euler_full_additive_backward(x0, h, T, N_copy, drift_original, arg_diff)
        
    else:
        X_T0 = Euler_full_additive(x0, h, T, N_copy, drift_original, arg_diff)
    G_T0 = np.mean(g(X_T0))
        
    while current_error > error_control: 
        if backward:
            X_T1 = Euler_full_additive_backward(X_T0, h, T_increment, N_copy, drift_original, arg_diff)
            
        else:    
            X_T1 = Euler_full_additive(X_T0, h, T_increment, N_copy, drift_original, arg_diff)
        G_T1 = np.mean(g(X_T1))
        current_error = np.abs(G_T1 - G_T0)
        print(T, current_error, G_T1 )
        T += 1
        X_T0 = X_T1 
        G_T0 = G_T1
                        
        if T > T_upper:
            break
        
          
    return G_T0, T-1

    
    
def Tamed_ground_truth_DQ(x0,h, T, N_copy, drift_original, arg_diff, error_control = 1e-5, T_increment = 1, T_upper = 100, backward = True):
    
    current_error = 1e+5
    if backward:
        
        X_T0 = Euler_full_additive_backward(x0, h, T, N_copy, drift_original, arg_diff)
        
    else:
        X_T0 = Tamed_Euler_full_additive(x0, h, T, N_copy, drift_original, arg_diff)
    G_T0 = np.mean(g(X_T0))
        
    while current_error > error_control: 
        if backward:
            X_T1 = Euler_full_additive_backward(X_T0, h, T_increment, N_copy, drift_original, arg_diff)
            
        else:    
            X_T1 = Tamed_Euler_full_additive(X_T0, h, T_increment, N_copy, drift_original, arg_diff, Tamed_drift_original)
        G_T1 = np.mean(g(X_T1))
        current_error = np.abs(G_T1 - G_T0)
        print(T, current_error, G_T1 )
        T += 1
        X_T0 = X_T1 
        G_T0 = G_T1
                        
        if T > T_upper:
            break
                  
    return G_T0, T-1    
    
# # # # # # # # # # # # # # # # # ## Performance  # # # # # # # # # # # # # # # # # # # # # # # # # # # 
def variance_comp(x0, h_seq,T_seq, N_copy,alpha, L, b0,drift_original,arg_diff):


    num_level=len(h_seq)
    
    
    sh_seq=[compute_sn(int(1/h_seq[i]), alpha,L, b0,drift_original) for i in range(num_level)]    
    
    a=np.zeros(num_level)
    
    for i in np.arange(num_level):
        
        print("Level", i)

        a[i]=np.var(g(EulerPoly_full_additive(x0, 
                                              h_seq[i],
                                              T_seq[i], 
                                              N_copy,
                                              sh_seq[i], 
                                              alpha, 
                                              L, 
                                              b0,
                                              drift_original,
                                              arg_diff)))
        print("Variance of the finest level of MC: ",a[i])
    

    
    b=np.zeros(num_level-1)
    
    for i in np.arange(1,num_level):
        
            print("Level", i)            
            x0_f=EulerPoly_full_additive(x0,
                                         h_seq[i],
                                         T_seq[i]-T_seq[i-1],
                                         N_copy,
                                         sh_seq[i],
                                         alpha, L,
                                         b0,
                                         drift_original,
                                         arg_diff)
            
            x_c,x_f=EulerPoly_coupling_full_additive(x0_f,
                                                     x0,
                                                     h_seq[i-1],
                                                     T_seq[i-1],
                                                     N_copy,
                                                     sh_seq[i],
                                                     sh_seq[i-1],
                                                     alpha,
                                                     L,
                                                     b0,
                                                     drift_original,
                                                     arg_diff)
            
            b[i-1]=np.var(g(x_f)-g(x_c))
            
            print("Variance of the this level of MLMC: ",b[i-1])
                
            
    return a, b


def performance_full_comp(gt, N_copies, x0, 
                          h_seq,T_seq,N_seq,
                          alpha, L, b0,
                          drift_original,arg_diff,
                          mlmc=True):
    
    sol_list=np.zeros(N_copies)
    time_list=np.zeros(N_copies)
    
    if mlmc:
        for i in range(N_copies):
            start_time = time.time()
            sol_list[i]=mlmc_frame(x0, h_seq,T_seq,N_seq,alpha, L, b0,drift_original,arg_diff)
            end_time=time.time()
            time_list[i]=end_time-start_time
            
    else:
        for i in range(N_copies):
            start_time = time.time()
            sol_list[i]=mc_frame(x0, h_seq[-1],T_seq[-1],N_seq[1],alpha, L, b0,drift_original,arg_diff)
            end_time=time.time()
            time_list[i]=end_time-start_time
            
    return np.sqrt(np.mean((sol_list-gt)**2)),np.std(sol_list), np.mean(time_list),np.std(time_list)     

# # # # # # # # # # # # # # # # # ## Noisy  # # # # # # # # # # # # # # # # # # # # # # # # # # #    
import random

def sampled_peuler_onestep(x,h, h_ref, sn, alpha, L, b0,drift_original, 
                           noisy_alpha, arg_diff, xi):

    
    def drift_noisy(x):
        return drift_original(x)+h_ref**(noisy_alpha/2)*np.random.standard_normal()
    
    return  x+compute_bn(x, h,sn, alpha, L, b0,drift_noisy)*h+arg_diff*xi*np.sqrt(h)

def sampled_peuler_full(x0, h,h_ref, T, N_copy, sn, alpha, L, b0,
                        drift_original, noisy_alpha, arg_diff):
    
    N_iter=int(T/h)
    
    xi_matrix=np.random.standard_normal(size=(N_copy,N_iter))
    
    output=np.zeros(N_copy)+x0
    
    for i in range(N_iter):
        output=sampled_peuler_onestep(output,h, h_ref,sn, alpha, L, b0,
                                      drift_original, noisy_alpha,
                                      arg_diff, xi_matrix[:,i])
    
    return output

def sampled_mc(x0, h,T,N_copy, alpha, L, b0,
               drift_original,noisy_alpha, arg_diff):
    

    sn = compute_sn(int(1/h), alpha, L, b0,drift_original)
    
    return np.mean(g(sampled_peuler_full(x0, 
                                         h,
                                         h,
                                         T,
                                          N_copy,
                                          sn,
                                          alpha,
                                          L,
                                          b0,
                                          drift_original,
                                          noisy_alpha,
                                          arg_diff)))   


def sampled_peuler_coupling_full(x0,y0, h_c, h_ref, T, N_copy, 
                                 sn_f, sn_c, alpha, L,b0,
                                 drift_original, noisy_alpha, arg_diff):
    
    assert len(x0)==N_copy
    
    N_iter=int(T/h_c)
    
    xi_matrix=np.random.standard_normal(size=(N_copy,N_iter*2))
    xi_cmatrix=(xi_matrix[:,1::2]+xi_matrix[:,::2])/np.sqrt(2)
    
    output_f=np.zeros(N_copy)+x0
    output_c=np.zeros(N_copy)+y0
    
    for i in range(N_iter):
        
        output_c=sampled_peuler_onestep(output_c,h_c,h_ref, sn_c, 
                                        alpha, L, b0,
                                        drift_original, noisy_alpha,
                                        arg_diff, xi_cmatrix[:,i])
        
        output_f=sampled_peuler_onestep(output_f,h_c/2,h_ref,sn_f, alpha, L, b0,
                                        drift_original,noisy_alpha,
                                        arg_diff, xi_matrix[:,2*i])
        
        output_f=sampled_peuler_onestep(output_f,h_c/2,h_ref,
                                        sn_f, alpha, L, b0,
                                        drift_original, noisy_alpha,
                                        arg_diff, xi_matrix[:,2*i+1])
    
    return output_c, output_f

def sampled_mlmc(x0, h_seq,T_seq,N_seq, alpha, L, b0,
                 drift_original,noisy_alpha,  arg_diff):
    
    num_level=len(h_seq)
    
    Y=0
    
    h_ref=h_seq[-1]
    for i in range(num_level):
        

        sh_seq=[compute_sn(int(1/h_seq[i]), alpha,L, b0,drift_original) for i in range(num_level)]    
        
        
        if i==0:
            Y+=np.mean(g(sampled_peuler_full(x0, h_seq[i],h_ref,
                                             T_seq[i], N_seq[i],
                                             sh_seq[i], alpha, L, b0,
                                             drift_original,noisy_alpha, arg_diff)))

        else:
            x0_f=sampled_peuler_full(x0,h_seq[i], h_ref,
                                     T_seq[i]-T_seq[i-1],N_seq[i],
                                     sh_seq[i], alpha, L, b0,
                                     drift_original,noisy_alpha, arg_diff)
            
            x_c,x_f=sampled_peuler_coupling_full(x0_f,x0, h_seq[i-1],h_ref,
                                                 T_seq[i-1], N_seq[i],
                                                 sh_seq[i], sh_seq[i-1],
                                                 alpha, L, b0,
                                                 drift_original,noisy_alpha, arg_diff)
            
            Y+=np.mean(g(x_f)-g(x_c))
            
    print("Sampled Level", i, Y, "\n")
            
    return Y 
   


def sampled_performance_full(gt, N_copies, x0, 
                             h_seq,T_seq,N_seq,
                             alpha,L, b0,
                             drift_original,noisy_alpha,arg_diff,
                             mlmc=True):
    
    sol_list=np.zeros(N_copies)
    time_list=np.zeros(N_copies)
    
    if mlmc:
        for i in range(N_copies):
            start_time = time.time()
            sol_list[i]=sampled_mlmc(x0, h_seq,T_seq,N_seq,alpha, L,
                                     b0,drift_original,noisy_alpha,arg_diff)
            end_time=time.time()
            time_list[i]=end_time-start_time
            
    else:
        for i in range(N_copies):
            start_time = time.time()
            sol_list[i]=sampled_mc(x0, h_seq[-1],T_seq[-1],N_seq,alpha, L,b0,
                                   drift_original,noisy_alpha, arg_diff)
            end_time=time.time()
            time_list[i]=end_time-start_time
            
    return np.sqrt(np.mean((sol_list-gt)**2)),\
           np.std(sol_list),\
           np.mean(time_list),\
           np.std(time_list)
# def sample_without_r(s,D):
    
#     aList = range(D)

    
#     return random.sample(aList, s)

# def sampled_peuler_onestep(x,h, sn, alpha, L, b0,drift_original, 
#                            arg_diff, xi,y_list,d1):

#     sampled_indices=sample_without_r(d1,len(y_list))
#     y_selected=[y_list[i] for i in sampled_indices]
    
#     def drift_noisy(x):
#         return drift_original(x)+np.mean(y_selected)
    
#     sn_current=compute_sn_noisy(int(1/h), alpha, L, b0,drift_noisy,sn)
#     return  x+compute_bn(x, h,sn, alpha, L, b0,drift_noisy)*h+arg_diff*xi*np.sqrt(h)

# def sampled_peuler_full(x0, h,T, N_copy, sn, alpha, L, b0,drift_original,
#                         arg_diff,y_list,d1):
    
#     N_iter=int(T/h)
    
#     xi_matrix=np.random.standard_normal(size=(N_copy,N_iter))
    
#     output=np.zeros(N_copy)+x0
    
#     for i in range(N_iter):
#         output=sampled_peuler_onestep(output,h, sn, alpha, L, b0,drift_original, 
#                            arg_diff, xi_matrix[:,i],y_list,d1)
    
#     return output

# def sampled_mc(x0, h,T,N_copy, alpha, L, b0,drift_original,arg_diff,y_list,d1):
    

#     sn = compute_sn(int(1/h), alpha, L, b0,drift_original)
    
#     return np.mean(g(sampled_peuler_full(x0, 
#                                              h,
#                                              T,
#                                              N_copy,
#                                              sn,
#                                              alpha,
#                                              L,
#                                              b0,
#                                              drift_original,
#                                              arg_diff,
#                                              y_list,d1)))   

# def sampled_peuler_coupling_full(x0,y0, h_c, T, N_copy, sn_f, sn_c, alpha, L,
#                                  b0,drift_original, arg_diff,y_list,d1):
    
#     assert len(x0)==N_copy
    
#     N_iter=int(T/h_c)
    
#     xi_matrix=np.random.standard_normal(size=(N_copy,N_iter*2))
#     xi_cmatrix=(xi_matrix[:,1::2]+xi_matrix[:,::2])/np.sqrt(2)
    
#     output_f=np.zeros(N_copy)+x0
#     output_c=np.zeros(N_copy)+y0
    
#     for i in range(N_iter):
        
#         output_c=sampled_peuler_onestep(output_c,h_c,
#                                            sn_c, alpha, L, b0,drift_original, 
#                                            arg_diff, xi_cmatrix[:,i],y_list,d1)
        
#         output_f=sampled_peuler_onestep(output_f,h_c/2,
#                                            sn_f, alpha, L, b0,drift_original,
#                                            arg_diff, xi_matrix[:,2*i],y_list,d1)
        
#         output_f=sampled_peuler_onestep(output_f,h_c/2,
#                                            sn_f, alpha, L, b0,drift_original, 
#                                            arg_diff, xi_matrix[:,2*i+1],y_list,d1)
    
#     return output_c, output_f


# def sampled_mlmc(x0, h_seq,T_seq,N_seq,alpha, L, b0,drift_original,arg_diff,y_list,d1):
    
#     num_level=len(h_seq)
    
#     Y=0
    
#     for i in range(num_level):
        

#         sh_seq=[compute_sn(int(1/h_seq[i]), alpha,L, b0,drift_original) for i in range(num_level)]    
        
        
#         if i==0:
#             Y+=np.mean(g(sampled_peuler_full(x0, h_seq[i],T_seq[i], N_seq[i],
#                                              sh_seq[i], alpha, L, b0,drift_original,
#                                              arg_diff,y_list,d1)))
#             print("Sampled Level", i, Y, "\n")
#         else:
#             x0_f=sampled_peuler_full(x0,h_seq[i], T_seq[i]-T_seq[i-1],N_seq[i],
#                                          sh_seq[i], alpha, L, b0,drift_original,
#                                          arg_diff,y_list,d1)
            
#             x_c,x_f=sampled_peuler_coupling_full(x0_f,x0, h_seq[i-1],T_seq[i-1], N_seq[i],
#                                                  sh_seq[i], sh_seq[i-1], alpha, L, b0,
#                                                  drift_original,
#                                                  arg_diff,y_list,d1)
            
#             Y+=np.mean(g(x_f)-g(x_c))
            
#             print("Sampled Level", i, Y, "\n")
            
#     return Y 

# def compute_sn_noisy(n, alpha, L, b0,drift_original,initial):
    
#     def error(x):
        
#         return b0-drift_original(x)-L*x-n**alpha

#     return optimize.newton(error,initial,maxiter=1000)   


# def sampled_performance_full(gt, N_copies, 
#                              x0, h_seq,T_seq,N_seq,alpha,
#                              L, b0,drift_original,arg_diff,
#                               y_list,d1, mlmc=True):
    
#     sol_list=np.zeros(N_copies)
#     time_list=np.zeros(N_copies)
    
#     if mlmc:
#         for i in range(N_copies):
#             start_time = time.time()
#             sol_list[i]=sampled_mlmc(x0, h_seq,T_seq,N_seq,alpha, L,
#                                      b0,drift_original,arg_diff,y_list,d1)
#             end_time=time.time()
#             time_list[i]=end_time-start_time
            
#     else:
#         for i in range(N_copies):
#             start_time = time.time()
#             sol_list[i]=sampled_mc(x0, h_seq[-1],T_seq[-1],N_seq,alpha, L,
#                                    b0,drift_original,arg_diff,y_list,d1)
#             end_time=time.time()
#             time_list[i]=end_time-start_time
            
#     return np.sqrt(np.mean((sol_list-gt)**2)),np.std(sol_list), np.mean(time_list),np.std(time_list)