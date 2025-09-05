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
timings = []
sizes = []
n_points = [2**k + 1 for k in range(5, 20)]
for n in n_points:   
    x = np.linspace(a, b, n)
    y = func(x)
    h = (b - a) / (n - 1)
    start = time.time()
    _ = SIMP42(y, h)
    elapsed = time.time() - start
    timings.append(elapsed)
    sizes.append(sys.getsizeof(y))

# Round-off timing/memory
plt.plot(n_points,  np.array(timings) * 1000,  marker='o')
plt.xlabel('Number of points')
plt.ylabel('Time (ms)')
plt.title('Runtime scaling for Simpson integration')
plt.grid(True)
plt.show()

plt.plot(n_points, sizes, marker='s')
plt.xlabel('Number of points')
plt.ylabel('Memory per array (bytes)')
plt.title('Memory scaling for Simpson integration')
plt.grid(True)
plt.show()