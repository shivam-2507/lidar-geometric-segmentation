import numpy as np

# generate some random data
np.random.seed(0)
n_points = 300

x = np.random.uniform(-5, 5, n_points)
y = np.random.uniform(-5, 5, n_points)
z = np.random.uniform(0, 0.02, n_points)  # flat z plane,
points = np.column_stack([x, y, z])

centroid = points.mean(axis=0)
centered = points - centroid
cov = np.cov(centered.T)

eigvals, eigvecs = np.linalg.eigh(cov)
normal = eigvecs[:, 0]  # smallest eigenvalue's eigenvector

print("Eigenvalues (small -> large):", eigvals)
print("Normal vector:", normal)
