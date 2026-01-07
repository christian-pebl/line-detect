import numpy as np
import matplotlib.pyplot as plt

# Create test data with a clear pattern
test_data = np.zeros((100, 50))

# Put a distinctive pattern at specific indices
# Pattern 1: rows 0-10 = value 10
test_data[0:10, :] = 10

# Pattern 2: rows 80-90 = value 20
test_data[80:90, :] = 20

# Pattern 3: rows 90-100 = value 30
test_data[90:100, :] = 30

print("Original data:")
print(f"  Rows 0-10 mean: {np.mean(test_data[0:10, :])}")
print(f"  Rows 80-90 mean: {np.mean(test_data[80:90, :])}")
print(f"  Rows 90-100 mean: {np.mean(test_data[90:100, :])}")

# Roll by -85 (move row 85 to position 0)
rotated = np.roll(test_data, -85, axis=0)

print("\nRotated data (rolled by -85):")
print(f"  Rows 0-10 mean: {np.mean(rotated[0:10, :])}")  # Should be ~18 (mix of 20 and 30)
print(f"  Row 0 mean: {np.mean(rotated[0, :])}")  # Should be 20 (was row 85)
print(f"  Rows 5-15 mean: {np.mean(rotated[5:15, :])}")  # Should be 30
print(f"  Rows 15-25 mean: {np.mean(rotated[15:25, :])}")  # Should be 10

print(f"\nAre they identical? {np.array_equal(test_data, rotated)}")

# Visualize
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.imshow(test_data, aspect='auto', cmap='hot')
ax1.set_title('Original')
ax1.set_ylabel('Row index')

ax2.imshow(rotated, aspect='auto', cmap='hot')
ax2.set_title('Rotated (roll -85)')
ax2.set_ylabel('Row index')

plt.savefig('rotation_test.png', dpi=150, bbox_inches='tight')
print("\nSaved rotation_test.png")
