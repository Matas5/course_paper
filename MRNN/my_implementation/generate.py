import argparse

from physionet_loader import FEATURES
from table_generation import (
  CleaningStatistics,
  CollectMeasurementCounts,
  DiscretizationStatistics,
  RawMeasurementStatistics,
  SaveTable,
  VariableMissingnessStatistics,
)

DIRECTORIES = [
  "../../dataset/original_dataset/set-a",
  "../../dataset/original_dataset/set-b",
  "../../dataset/original_dataset/set-c"
]

INTERVAL_SIZES = [5, 15, 30, 60, 120, 240]
DEFAULT_INTERVAL = 60


def main():
  parser = argparse.ArgumentParser()

  parser.add_argument(
    "tables",
    nargs="+", # allows multiple arguments after the name of the file
    choices=["measurements", "discretization", "missingness", "cleaning"]
  )

  tables = parser.parse_args().tables

  raw_counts, interval_counts, data = CollectMeasurementCounts(
    DIRECTORIES,
    FEATURES,
    INTERVAL_SIZES,
    include_raw=True,
    value_interval=DEFAULT_INTERVAL
  )

  if "measurements" in tables:
    statistics = RawMeasurementStatistics(raw_counts, FEATURES)
    SaveTable(statistics, "measurement_statistics")

  if "discretization" in tables:
    statistics = DiscretizationStatistics(interval_counts)
    SaveTable(statistics, "discretization_statistics")

  if "missingness" in tables:
    statistics = VariableMissingnessStatistics(data, FEATURES)
    SaveTable(statistics, "variable_missingness")

  if "cleaning" in tables:
      statistics = CleaningStatistics(data, FEATURES)
      SaveTable(statistics, "cleaning_statistics")

if __name__ == "__main__":
  main()
