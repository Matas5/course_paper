
from physionet_loader import load_dataset, FEATURES
import numpy as np

import time

directories = [
  "../../dataset/original_dataset/set-a",
  "../../dataset/original_dataset/set-b",
  "../../dataset/original_dataset/set-c"
]

start = time.time()

data, patient_ids = load_dataset(directories)

end = time.time()

print("Time it took to load the datase ", end - start, " seconds")

print("Shape:", data.shape)
print("Data type:", data.dtype)
print("Number of patients:", len(patient_ids))
print("Total entries:", data.size)
print("Observed entries:", (~np.isnan(data)).sum())
print("Missing entries:", np.isnan(data).sum())
print("Missing percentage:", np.isnan(data).mean() * 100)
print("Memory usage (MiB):", data.nbytes / 1024**2)


# missingness ratio for each feature in the loaded dataset
for i, feature in enumerate(FEATURES):
    missing_ratio = np.isnan(data[:, :, i]).mean()

    print(f"{feature:15} {missing_ratio:.2%} missing")

