import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 1. Generate 100 points scattered on a table (z = 0 + slight noise)
np.random.seed(42)
x = np.random.uniform(-5, 5, 100)
y = np.random.uniform(-5, 5, 100)
z = np.random.normal(0, 0.1, 100)  # Very small spread up/down
points = np.vstack((x, y, z)).T

# 2. Compute centroid and normal (smallest eigenvector)
centroid = points.mean(axis=0)
centered = points - centroid
cov = np.cov(centered.T)
eigvals, eigvecs = np.linalg.eigh(cov)
normal = eigvecs[:, 0]  # First column corresponds to the smallest eigenvalue

# 3. Plotting
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

# Plot the points
ax.scatter(points[:, 0], points[:, 1], points[:, 2],
           alpha=0.6, label="Data points")

# Plot the surface normal vector starting from the center
ax.quiver(
    centroid[0], centroid[1], centroid[2],
    normal[0], normal[1], normal[2] * 3,  # Scale up z for visibility
    color='r', length=2.0, arrow_length_ratio=0.2, label="Surface Normal (Min Spread)"
)

ax.set_title("3D Point Cloud & Surface Normal")
ax.set_xlabel("X (Left-Right)")
ax.set_ylabel("Y (Front-Back)")
ax.set_zlabel("Z (Up-Down)")
ax.legend()
plt.show()
