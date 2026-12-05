
from table_generation import RawMeasurementStatistics
from physionet_loader import FEATURES

directories = [
  "../../dataset/original_dataset/set-a",
  "../../dataset/original_dataset/set-b",
  "../../dataset/original_dataset/set-c"
]

statistics = RawMeasurementStatistics(directories, FEATURES)

print(statistics.to_string(
    index=False,
    float_format="%.2f"
))

from pathlib import Path

output_dir = Path("table_results")
output_dir.mkdir(parents=True, exist_ok=True)

statistics.to_latex(
  output_dir / "measurement_statistics.tex",
  index=False,
  float_format="%.2f",
  escape=True
)

statistics.to_csv(
  output_dir / "measurement_statistics.csv",
  index=False,
  float_format="%.2f"
)