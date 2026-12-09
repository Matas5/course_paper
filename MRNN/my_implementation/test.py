
from physionet_loader import load_dataset, FEATURES
import numpy as np

import time

from normalization import (
    MinMaxNormalization,
    InverseMinMaxNormalization,
    ZScoreNormalization,
    InverseZScoreNormalization
)

directories = [
  "../../dataset/original_dataset/set-a",
  "../../dataset/original_dataset/set-b",
  "../../dataset/original_dataset/set-c"
]

start = time.time()

data, patient_ids = load_dataset(directories)

end = time.time()

print("Time it took to load the dataset", end - start, "seconds")

print("Shape:", data.shape)
print("Data type:", data.dtype)
print("Number of patients:", len(patient_ids))
print("Total entries:", data.size)
print("Observed entries:", (~np.isnan(data)).sum())
print("Missing entries:", np.isnan(data).sum())
print("Missing percentage:", np.isnan(data).mean() * 100)
print("Memory usage (MiB):", data.nbytes / 1024**2)

print(np.isnan(data).all(axis=(1, 2)).sum())

minmax_data, minmax_params = MinMaxNormalization(data)
zscore_data, zscore_params = ZScoreNormalization(data)

print(
    f"{'Feature':15} "
    f"{'Missingness':>12} "
    f"{'Min':>12} "
    f"{'Max':>12} "
    f"{'Mean':>12} "
    f"{'Std':>12} "
    f"{'MM Min':>10} "
    f"{'MM Max':>10} "
    f"{'Z Mean':>10} "
    f"{'Z Std':>10} "
    f"{'Z Min':>10} "
    f"{'Z Max':>10}"
)

print("-" * 136)

for i, feature in enumerate(FEATURES):

    values = data[:, :, i]
    mm_values = minmax_data[:, :, i]
    z_values = zscore_data[:, :, i]

    missing_ratio = np.isnan(values).mean()

    print(
        f"{feature:15} "
        f"{missing_ratio:12.2%} "
        f"{np.nanmin(values):12.2f} "
        f"{np.nanmax(values):12.2f} "
        f"{np.nanmean(values):12.2f} "
        f"{np.nanstd(values):12.2f} "
        f"{np.nanmin(mm_values):10.4f} "
        f"{np.nanmax(mm_values):10.4f} "
        f"{np.nanmean(z_values):10.4f} "
        f"{np.nanstd(z_values):10.4f} "
        f"{np.nanmin(z_values):10.4f} "
        f"{np.nanmax(z_values):10.4f}"
    )


from table_generation import CollectMeasurementCounts

data, patient_ids = load_dataset(
  directories,
  interval_size=60,
  keep_measurement="last",
  clean=True
)

_, _, table_data = CollectMeasurementCounts(
  directories,
  FEATURES,
  interval_sizes=[60],
  value_interval=60,
  clean=True
)

np.testing.assert_array_equal(data, table_data)

print("Both preprocessing pipelines produce identical data.")