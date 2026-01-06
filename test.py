import torch

# 1. CREATE DUMMY DATA
# Shape: (Batch_Size, Window_Size, Features) -> (10, 30, 24)
original_data = torch.randn(10, 30, 24)
print(f"Original Shape: {original_data.shape}")

# ==========================================
# STEP 1: CONVERT (Stack & Reshape Features)
# ==========================================

# We use -1 to automatically calculate the total stacked samples (10 * 30 = 300)
# We specify 6, 4 to reshape the feature dimension
transformed_data = original_data.reshape(-1, 6, 4)

print(f"Transformed Shape: {transformed_data.shape}")
# Result: (300, 6, 4) 
# This is (Sequences * Windows) x (Height) x (Width)

# ==========================================
# STEP 2: REVERT (Unstack & Restore)
# ==========================================

# To revert, you MUST know the original Batch and Window sizes.
N = 10  # Original number of sequences
W = 30  # Original window size

# Reshape back: 
# 1. Split the first dimension back into N and W
# 2. Flatten the 6x4 back into 24 (-1 handles this automatically)
reverted_data = transformed_data.reshape(N, W, -1)

print(f"Reverted Shape:    {reverted_data.shape}")
# Result: (10, 30, 24)

# Verify the data is identical
print(f"Is data lost? {not torch.allclose(original_data, reverted_data)}")