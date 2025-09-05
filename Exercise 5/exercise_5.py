import numpy as np
import matplotlib.pyplot as plt

# Data
x = np.array([0, 0.1341, 0.2693, 0.4034, 0.5386, 0.6727,
                  0.8079, 0.9421, 1.0767, 1.2114, 1.3460, 1.4801,
                  1.6153, 1.7495, 1.8847, 2.0199, 2.1540, 2.2886,
                  2.4233, 2.5579, 2.6921, 2.8273, 2.9614, 3.0966,
                  3.2307, 3.3659, 3.5000])
    
y = np.array([0, 0.0310, 0.1588, 0.3767, 0.6452, 0.8780,
                  0.9719, 1.0000, 0.9918, 0.9329, 0.8198, 0.7707,
                  0.8024, 0.7674, 0.6876, 0.5937, 0.5778, 0.4755,
                  0.3990, 0.3733, 0.2870, 0.2156, 0.2239, 0.1314,
                  0.1180, 0.0707, 0.0259])

n_data = len(x)
def fit_measure(y_data, y_fit, polynomial_order):
    residuals = y_data - y_fit
    sum_squared_residuals = np.sum(residuals**2)
    return sum_squared_residuals / (n_data - 2 * polynomial_order)

fit_measures = []
polynomials = []

# Test polynomial orders from 2 to 8
orders = range(2, 9)
for order in orders:
    coeffs = np.polyfit(x, y, order)
    poly = np.poly1d(coeffs)
    y_fit = poly(x)

    fm = fit_measure(y, y_fit, order)
        
    fit_measures.append(fm)
    polynomials.append(poly)

# Choose best order
best_order_idx = np.argmin(fit_measures)
best_order = orders[best_order_idx]
best_poly = polynomials[best_order_idx]

# Plot results
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
x_fine = np.linspace(0, 3.5, 1000)
y_fine = best_poly(x_fine)

# Data and fit
ax1.plot(x, y, 'ro', markersize=6, label='Data')
ax1.plot(x_fine, y_fine, 'b-', linewidth=2, label=f'Polynomial fit (order {best_order})')
ax1.set_xlabel('Radius')
ax1.set_ylabel('Intensity')
ax1.set_title('Laser Beam Intensity')
ax1.legend()
ax1.grid(True)

# Fit measure vs polynomial order
ax2.plot(orders, fit_measures, 'go-', linewidth=2, markersize=6)
ax2.axvline(best_order, color='r', linestyle='--', alpha=0.7, label=f'Best order: {best_order}')
ax2.set_xlabel('Polynomial Order')
ax2.set_ylabel('Fit Measure')
ax2.set_title('Fit Measure vs Polynomial Order')
ax2.legend()
ax2.grid(True)
    
plt.tight_layout()
plt.show()

# Try piecewise fitting with split data at x = 1.5
split_idx = np.where(x <= 1.5)[0][-1] + 1
    
x1, y1 = x[:split_idx], y[:split_idx]
x2, y2 = x[split_idx-1:], y[split_idx-1:]

# Test different order combinations for piecewise fitting
best_piecewise_fit = float('inf')
best_orders = None

for order1 in range(2, 8):  
    for order2 in range(2, 8): 
        poly1 = np.poly1d(np.polyfit(x1, y1, order1))
        poly2 = np.poly1d(np.polyfit(x2, y2, order2))
        
        y_fit_combined = np.concatenate([poly1(x1), poly2(x2[1:])])
        fm = fit_measure(y, y_fit_combined, (order1 + order2) / 2)
        
        if fm < best_piecewise_fit:
            best_piecewise_fit = fm
            best_orders = (order1, order2)

order1, order2 = best_orders
poly1 = np.poly1d(np.polyfit(x1, y1, order1))
poly2 = np.poly1d(np.polyfit(x2, y2, order2))
    
# Plot piecewise fit
x1_fine = np.linspace(x1[0], x1[-1], 500)
x2_fine = np.linspace(x2[0], x2[-1], 500)
y1_fine = poly1(x1_fine)
y2_fine = poly2(x2_fine)
    
plt.figure(figsize=(10, 6))
plt.plot(x, y, 'ro', markersize=6, label='Data')
plt.plot(x1_fine, y1_fine, 'b-', linewidth=2, label=f'Piece 1 (order {order1})')
plt.plot(x2_fine, y2_fine, 'g-', linewidth=2, label=f'Piece 2 (order {order2})')
plt.axvline(1.5, color='k', linestyle='--', alpha=0.5, label='Split point')
plt.xlabel('Radius')
plt.ylabel('Intensity')
plt.title('Piecewise Polynomial Fit')
plt.legend()
plt.grid(True)
plt.show()