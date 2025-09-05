import numpy as np
import matplotlib.pyplot as plt

# initialization
def func(x):
    return x**4 - 2*x**3

def func_first_derivative(x):
    return 4*x**3 - 6*x**2

def func_second_derivative(x):
    return 12*x**2 - 12*x

def func_third_derivative(x):
    return 24*x - 12

x_array = [0 ,1, 1.5, 2]

abs_err_fd = {x: [] for x in x_array}
abs_err_bd = {x: [] for x in x_array}
abs_err_cd = {x: [] for x in x_array}

est_err_fd = {x: [] for x in x_array}
est_err_bd = {x: [] for x in x_array}
est_err_cd = {x: [] for x in x_array}

num_points = 200
h = np.logspace(-30, 18, num_points)

for x in x_array:

    for n in range(num_points):
        # forward difference
        fd = (func(x + h[n]) - func(x)) / h[n]
        # backward difference
        bd = (func(x) - func(x - h[n])) / h[n]
        # central difference        
        cd = (func(x + h[n]) - func(x - h[n])) / (2 * h[n])
        # exact result
        ed = func_first_derivative(x)

        # absolute error
        fde = np.abs(fd - ed)
        bde = np.abs(bd - ed)
        cde = np.abs(cd - ed)
        
        # store absolute errors
        abs_err_fd[x].append(fde)
        abs_err_bd[x].append(bde)
        abs_err_cd[x].append(cde)

        # store estimate error
        est_err_fd[x].append((h[n] / 2) * (func_second_derivative(x)))
        est_err_bd[x].append((h[n] / 2) * (func_second_derivative(x)))
        est_err_cd[x].append((h[n]**2 / 6) * (func_third_derivative(x)))

# Plot absolute error vs step size (log-log)
for x in x_array:       
    plt.loglog(h, abs_err_fd[x], label=f'Forward Diff at x = {x}', linestyle='--')   
    plt.loglog(h, est_err_fd[x], label=f'FD estimated error at x = {x}')
plt.xlabel('Step size (h)')
plt.ylabel('Absolute Error')                            
plt.title('Absolute Error of Numerical Derivatives')
plt.legend(fontsize=8)    
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.show()

for x in x_array:       
    plt.loglog(h, abs_err_bd[x], label=f'Backward Diff at x = {x}', linestyle='-.')
    plt.loglog(h, est_err_bd[x], label=f'BD estimated error at x = {x}')
plt.xlabel('Step size (h)')
plt.ylabel('Absolute Error')                            
plt.title('Absolute Error of Numerical Derivatives')
plt.legend(fontsize=8)    
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.show()

for x in x_array:       
    plt.loglog(h, abs_err_cd[x], label=f'Central Diff at x = {x}', linestyle='-')     
    plt.loglog(h, est_err_cd[x], label=f'CD estimated error at x = {x}')
plt.xlabel('Step size (h)')
plt.ylabel('Absolute Error')                            
plt.title('Absolute Error of Numerical Derivatives')
plt.legend(fontsize=8)    
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.show()

for x in x_array:
    # Convert error list to numpy array for easy min search
    fd_errs = np.array(abs_err_fd[x])
    bd_errs = np.array(abs_err_bd[x])
    cd_errs = np.array(abs_err_cd[x])

    # Get index of min error
    i_fd = np.argmin(fd_errs)
    i_bd = np.argmin(bd_errs)
    i_cd = np.argmin(cd_errs)

    # Corresponding h values
    h_fd = h[i_fd]
    h_bd = h[i_bd]
    h_cd = h[i_cd]

    print(f"x = {x}")
    print(f"  Forward min error = {fd_errs[i_fd]:.2e} at h = {h_fd:.2e}")
    print(f"  Backward min error = {bd_errs[i_bd]:.2e} at h = {h_bd:.2e}")
    print(f"  Central min error = {cd_errs[i_cd]:.2e} at h = {h_cd:.2e}")
    print("\n")