import numpy as np

# generate some random data
np.random.seed(0)
n_points = 300

x = np.random.uniform(-5, 5, n_points)
y = np.random.uniform(-5, 5, n_points)
z = np.random.uniform(0, 0.02, n_points) # flat z plane, 

# Pass them as a list of arrays (each array is treated as a row/variable)
cov_matrix = np.cov([x, y, z])

print("3x3 Covariance Matrix:\n", cov_matrix)
