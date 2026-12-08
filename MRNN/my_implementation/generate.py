import argparse

from physionet_loader import FEATURES
from table_generation import (
  CleaningRulesTable,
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
    choices=["measurements", "discretization", "missingness", "cleaning", "cleaning_rules"]
  )

  # adds ability to add the flag "cleaned"
  parser.add_argument(
    "--cleaned",
    action="store_true",
    help="Generate statistics on cleaned measurements"
  )

  # parses the tables needed and the arguments
  args = parser.parse_args()
  tables = args.tables

  # Generate the cleaning rules table
  if "cleaning_rules" in tables:
    statistics = CleaningRulesTable(FEATURES)
    SaveTable(statistics, "cleaning_rules")
  
  # No dataset parsing is needed if only rules are requested
  if all(table == "cleaning_rules" for table in tables):
    return

  suffix = "_cleaned" if args.cleaned else ""

  cleaning_counts = [] if "cleaning" in tables else None

  raw_counts, interval_counts, data = CollectMeasurementCounts(
    DIRECTORIES,
    FEATURES,
    INTERVAL_SIZES,
    include_raw=True,
    value_interval=DEFAULT_INTERVAL,
    clean=args.cleaned,
    cleaning_counts=cleaning_counts
  )

  if "measurements" in tables:
    statistics = RawMeasurementStatistics(raw_counts, FEATURES)
    SaveTable(statistics, f"measurement_statistics{suffix}")

  if "discretization" in tables:
    statistics = DiscretizationStatistics(interval_counts)
    SaveTable(statistics, f"discretization_statistics{suffix}")

  if "missingness" in tables:
    statistics = VariableMissingnessStatistics(data, FEATURES)
    SaveTable(statistics, f"variable_missingness{suffix}")

  if "cleaning" in tables:
    statistics = CleaningStatistics(cleaning_counts, FEATURES)
    SaveTable(statistics, "cleaning_statistics")

if __name__ == "__main__":
  main()


