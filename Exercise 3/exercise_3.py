import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate

def f_r13a(x):
    # Function to integrate for R1.3(a)
    #
    # y = exp(x-1) + exp(2-x) for x=1 to x=2, and y=0 otherwise
    #
    # Usage:
    # y = f_r13a(x);
    # where x is a vector of x values

    y = np.zeros_like(x)

    n = np.where((x >= 1) & (x <= 2))

    y[n] = np.exp(x[n] - 1) + np.exp(2 - x[n])

    return y
    
exact_value = 2 * np.e - 2
n_points = np.logspace(1, 4, 50, dtype=int)
trapezoid_err = []
h_array = []
a = 0
b = 3
    
for n in n_points:
    x = np.linspace(a, b, n)
    y = f_r13a(x)
    h = (b - a) / (n - 1)

    trapezoid = integrate.trapezoid(y, x)
    h_array.append(h)
    trapezoid_err.append(np.abs(trapezoid - exact_value))

# Making sure the function behavior at the boundaries
print("Function values at key points:")
test_points = [0.0, 0.9999, 1.0, 1.5, 2.0, 2.0001, 3.0]
for pt in test_points:
    val = f_r13a(np.array([pt]))[0]
    print(f"f_r13a({pt:6.4f}) = {val:.6f}")
    
# Split the plotting into two subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
# Function plot
x_plot = np.linspace(0, 3, 1000)
y_plot = f_r13a(x_plot)
ax1.plot(x_plot, y_plot, 'b-', linewidth=2, label='f(x)')
ax1.axvline(x=1, color='r', linestyle='--', alpha=0.7, label='Discontinuity at x=1')
ax1.axvline(x=2, color='r', linestyle='--', alpha=0.7, label='Discontinuity at x=2')
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_title('Function with Discontinuities')
ax1.grid(True)
ax1.legend()
    
# Error plot
ax2.loglog(h_array, trapezoid_err, 'b.-', label='Trapezoid')
ax2.set_xlabel('Step Size h')
ax2.set_ylabel('Absolute Error')
ax2.set_title('Error vs Step Size for Integration over Discontinuities')
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()