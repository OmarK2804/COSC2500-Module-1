import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate

# initialization
def f(x):
    return np.exp(-x)

exact_value = 1  

err_fixed_h = []
err_fixed_n = []

fixed_h = 0.01  
fixed_n = 1000  

upper_limits = np.linspace(1, 25, 50)
for limit in upper_limits:
    # Method 1: Fixed step size
    n_points = max(2, int(limit / fixed_h) + 1) 
    x1 = np.linspace(0, limit, n_points)
    y1 = f(x1)
            
    integral1 = integrate.trapezoid(y1, x1)
    err1 = abs(integral1 - exact_value)
    err_fixed_h.append(err1)
        
    # Method 2: Fixed number of points
    x2 = np.linspace(0, limit, fixed_n)
    y2 = f(x2)
    integral2 = integrate.trapezoid(y2, x2)
    err2 = abs(integral2 - exact_value)
    err_fixed_n.append(err2)
    
# Plot results
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
# Fixed step size
ax1.semilogy(upper_limits, err_fixed_h, 'r.-', label='Trapezoid')
ax1.set_xlabel('Upper Integration Limit')
ax1.set_ylabel('Absolute Error')
ax1.set_title('Fixed Step Size (h = 0.01)')
ax1.grid(True)

# Fixed number of steps
ax2.semilogy(upper_limits, err_fixed_n, 'g.-', label='Trapezoid')
ax2.set_xlabel('Upper Integration Limit')
ax2.set_ylabel('Absolute Error')
ax2.set_title('Fixed Number of Points (n = 1000)')
ax2.grid(True)

plt.tight_layout()
plt.show()