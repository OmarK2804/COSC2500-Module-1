import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate
import time
import sys

def SIMP42(Y, h):
    # One form of Simpson's rule (the numbers don't really mean anything).
    #
    # Input:
    #  Y = f(X), where f is the function to be integration;
    #   X needs to be uniformly spaced vector with an odd number of points;
    #   Please give Y as a row vector, or code will probably break...
    #  h is the step-size;
    #
    # Output
    #  Area is the approximated integral.
    
    n = Y.size
    if n == 1:
        raise ValueError('Code cannot do integration at a point.')
    elif n % 2 == 0:
        raise ValueError('Y has an even number of points. Please use an odd number of points.')

    Y_mid = np.sum(4 * Y[1:n-1:2])
    Y_end = np.sum(2 * Y[2:n-2:2])
    Area = h / 3 * (Y_mid + Y_end + Y[0] + Y[-1])
    
    return Area

# initialization

def func(x):
    y = np.cos(x)
    return y

a = 0
b = np.pi / 2
func_integral_a_b = 1

c = 0
d = np.pi
func_integral_c_d = 0

def func2(x):
    y = np.sin(x**2) + 1
    return y

a2 = 0
b2 = 10
func2_integral_a2_b2 = 10.58367089992962334

n_points = [3, 5, 9, 17, 33, 65, 129, 257, 513, 1025, 2049]

def main(f, a, b, integral):
    h_array = []
    trapezoid_err = []
    simp_err = []
    for n in n_points:
        x = np.linspace(a, b, n)
        y = f(x)
        h = (b - a) / (n - 1)

        trapezoid = integrate.trapezoid(y, x)
        simp = SIMP42(y, h)
    
        h_array.append(h)
        trapezoid_err.append(np.abs(trapezoid - integral))
        simp_err.append(np.abs(simp - integral))

    return np.array(h_array), np.array(trapezoid_err), np.array(simp_err)

h_array1, trap_err1, simp_err1 = main(func, a, b, func_integral_a_b)
h_array2, trap_err2, simp_err2 = main(func, c, d, func_integral_c_d)
h_array3, trap_err3, simp_err3 = main(func2, a2, b2, func2_integral_a2_b2)

quad_val1, _ = integrate.quad(func, a, b)
quad_val2, _ = integrate.quad(func, c, d)
quad_val3, _ = integrate.quad(func2, a2, b2)

# integral cos x from 0 to pi/2
plt.loglog(h_array1, trap_err1, marker='o', label='Trapezoid')
plt.loglog(h_array1, simp_err1, marker='s', label='Simpson')
plt.axhline(abs(quad_val1 - func_integral_a_b), color='k', linestyle='--', label='Adaptive (quad)')
plt.xlabel('Step size h')
plt.ylabel('Absolute error')
plt.title('Integration Error Comparison (0, π/2)')
plt.legend(fontsize=8)
plt.grid(True, which='both', ls='--', linewidth=0.5)
plt.show()

# integral cos x from 0 to pi
plt.loglog(h_array2, trap_err2, marker='o', label='Trapezoid')
plt.loglog(h_array2, simp_err2, marker='s', label='Simpson')
plt.axhline(abs(quad_val2 - func_integral_c_d), color='k', linestyle='--', label='Adaptive (quad)')
plt.xlabel('Step size h')
plt.ylabel('Absolute error')
plt.title('Integration Error Comparison (0, π)')
plt.legend(fontsize=8)
plt.grid(True, which='both', ls='--', linewidth=0.5)
plt.show()

# integral sin x^2 + 1 from 0 to 10
plt.loglog(h_array3, trap_err3, marker='o', label='Trapezoid')
plt.loglog(h_array3, simp_err3, marker='s', label='Simpson')
plt.axhline(abs(quad_val3 - func2_integral_a2_b2), color='k', linestyle='--', label='Adaptive (quad)')
plt.xlabel('Step size h')
plt.ylabel('Absolute error')
plt.title('Integration Error Comparison (0, 10)')
plt.legend(fontsize=8)
plt.grid(True, which='both', ls='--', linewidth=0.5)
plt.show()

print(f'cos(x) from 0 to pi/2: {abs(quad_val1 - func_integral_a_b)}')
print(f'cos(x) from 0 to pi: {abs(quad_val2 - func_integral_c_d)}')
print(f'sin(x^2) + 1 from 0 to 10: {abs(quad_val3 - func2_integral_a2_b2)}')