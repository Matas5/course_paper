
from pathlib import Path

import numpy as np
import pandas as pd
from physionet_cleaning import REMOVAL_RULES, CleanDataset, CleanMeasurements
from physionet_loader import FEATURE_UNITS

NUM_MINUTES = 48 * 60


# Saves tables in LaTeX and CSV format and prints them
def SaveTable(statistics, filename):
  # outputs to /table_results
  output_dir = Path("table_results")
  output_dir.mkdir(parents=True, exist_ok=True)

  # converts Pandas DataFrame to Latex table code
  statistics.to_latex(
    output_dir / f"{filename}.tex",
    index=False,
    float_format="%.2f",
    escape=True
  )

  # converts the DataFrame to a csv file for better viewing in the editor
  statistics.to_csv(
    output_dir / f"{filename}.csv",
    index=False,
    float_format="%.2f"
  )

  # formats a string to print it to terminal
  print(statistics.to_string(
    index=False,
    float_format=lambda x: f"{x:.2f}"
  ))

  # prints out what it's saved
  print(f"\nSaved: {output_dir / filename}.tex")
  print(f"Saved: {output_dir / filename}.csv")


# Counts how many measurements exist for each variable
def CountMeasurements(df, features):
  # df["value"].notna() - returns a boolean series which we use to filter the given datframe
  df = df[df["Value"].notna()]
  df = df[df["Value"] != -1]

  # counts how many times a unique value appears
  counts = df["Parameter"].value_counts()

  # for features that were not present in the patient, fills them with 0 and adds them to the array
  counts = counts.reindex(features, fill_value=0)

  return counts.to_numpy()


# Shared data parsing function for all three tables
# features - variables to include
# interval_sizes - array of discretization intervals to test and include in the table
# include_raw - whether to calculate raw measurement counts
# value_interval - interval size for which to retain actual measurement values
def CollectMeasurementCounts(
  directories,
  features,
  interval_sizes,
  include_raw=False,
  value_interval=None,
  clean=False,
  cleaning_counts=None
):
  # will contain measurement counts for each feature per patient
  raw_counts = []

  # will contain discretized measurement matrix per patient
  patient_values = []

  # creates a dictionary for each interval size with the size of the interval as the name and an array as a place to store measurement counts
  interval_counts = {
    size: [] for size in interval_sizes
  }

  # we're being very careful here, god forbid something breaks it has to be divisible
  for size in interval_sizes:
    if size <= 0 or NUM_MINUTES % size != 0:
      raise ValueError(f"Invalid interval size: {size}")

  # processing all the files in the directories
  for directory in directories:
    files = sorted(Path(directory).glob("*.txt"))

    if not files:
      raise FileNotFoundError(
        f"No patient files found in {directory}"
      )

    print(f"Processing {directory}: {len(files)} patients")

    for file in files:

      # doing the same stuff as in physionet_loader.py
      df = pd.read_csv(file)

      time = df["Time"].str.split(":", expand=True)

      df["Minutes"] = (
        time[0].astype(int) * 60
        + time[1].astype(int)
      )

      # the time range is from 00:00 to 47:59
      df = df[df["Minutes"].between(0, NUM_MINUTES - 1)]
      df = df[df["Parameter"].isin(features)]

      # Clean raw measurements and optionally collect cleaning statistics
      if clean or cleaning_counts is not None:

        cleaned_df = CleanMeasurements(df)

        if cleaning_counts is not None:

          original = df["Value"].astype(float)
          cleaned = cleaned_df["Value"]

          # Originally observed measurements
          observed = original.notna() & (original != -1)

          # Measurements that were corrected and retained
          corrected = (
            observed
            & cleaned.notna()
            & (original != cleaned)
          )

          # Measurements that were removed
          removed = observed & cleaned.isna()

          cleaning_counts.append([
            CountMeasurements(df[observed], features),
            CountMeasurements(df[corrected], features),
            CountMeasurements(df[removed], features)
          ])

        if clean:
          df = cleaned_df

      # aggregation will select the last VALID measurement
      df = df[df["Value"].notna()]
      df = df[df["Value"] != -1]

      # calculate raw measurement counts before aggregation
      if include_raw:
        raw_counts.append(
          CountMeasurements(df, features)
        )

      # Sort chronologically before aggregation
      # "stable" keeps order the same as original if it was taken on the same minute
      df = df.sort_values("Minutes", kind="stable")

      for size in interval_sizes:
        # creates different sized bins
        binned = df.assign(
          Interval=df["Minutes"] // size
        )

        # aggregates variables into the bins
        binned = binned.drop_duplicates(
          subset=["Interval", "Parameter"],
          keep="last"
        )

        # counts the measurements after discritization
        interval_counts[size].append(
          CountMeasurements(binned, features)
        )

        # Retain actual aggregated values for our value_interval
        if size == value_interval:
          values = binned.copy()
          values["Value"] = values["Value"].replace(-1, np.nan)

          # pivots the table
          values = values.pivot(
            index="Interval",
            columns="Parameter",
            values="Value"
          )

          # makes the shape of each patient the same
          values = values.reindex(
            index=range(NUM_MINUTES // size),
            columns=features
          )
          # converts to numpy array
          patient_values.append(
            values.to_numpy(dtype=np.float32)
          )

  # Combine raw measurement counts
  raw_counts = (
    np.stack(raw_counts, axis=0)
    if include_raw else None
  )

  # Combine observation counts for each bin size
  interval_counts = {
    size: np.stack(counts, axis=0)
    for size, counts in interval_counts.items()
  }

  # Combine actual patient measurements
  data = (
    np.stack(patient_values, axis=0)
    if patient_values else None
  )

  return raw_counts, interval_counts, data


def RawMeasurementStatistics(counts, features):
  print("Patients processed:", counts.shape[0])
  print("Variables:", counts.shape[1])

  statistics = pd.DataFrame({
    "Variable": features,
    "Mean": np.mean(counts, axis=0),
    # "SD": np.std(counts, axis=0),
    "Median": np.median(counts, axis=0).round().astype(int),
    "Min": np.min(counts, axis=0),
    "Max": np.max(counts, axis=0),
    "No observations (%)": np.mean(counts == 0, axis=0) * 100
    # "Total": np.sum(counts, axis=0)
  })

  statistics = statistics.sort_values(
    by="Mean",
    ascending=False
  ).reset_index(drop=True)

  return statistics


def DiscretizationStatistics(interval_counts):
  statistics = []

  for size, counts in sorted(interval_counts.items()):
    num_intervals = NUM_MINUTES // size

    # calculates total possible entries
    total_entries = (
      counts.shape[0]
      * num_intervals
      * counts.shape[1]
    )

    observed_entries = np.sum(counts)

    # calculates the missing ratio
    missing_ratio = (
      1 - observed_entries / total_entries
    )

    statistics.append({
      "Bin size (min)": size,
      "Time steps": num_intervals,
      "Entries per patient": num_intervals * counts.shape[1],
      "Observed entries per patient": observed_entries / counts.shape[0],
      "Missingness (%)": missing_ratio * 100
    })

  return pd.DataFrame(statistics)


def VariableMissingnessStatistics(data, features):

  # Calculate mean and standard deviation
  mean = np.nanmean(data, axis=(0, 1))
  std = np.nanstd(data, axis=(0, 1))

  # Calculate coefficient of variation
  cv = np.divide(
    std,
    mean,
    out=np.full_like(std, np.nan),
    where=mean > 0
  ) * 100

  statistics = pd.DataFrame({
    "Variable": features,
    "Unit": [FEATURE_UNITS[feature] for feature in features],
    "Missing (%)": np.isnan(data).mean(axis=(0, 1)) * 100,
    "Min": np.nanmin(data, axis=(0, 1)),
    "Max": np.nanmax(data, axis=(0, 1)),
    # "P1": np.nanpercentile(data, 1, axis=(0, 1)),
    "Mean": mean,
    "Median": np.nanmedian(data, axis=(0, 1)),
    # "P99": np.nanpercentile(data, 99, axis=(0, 1)),
    "SD": std,
    # "CV (%)": cv
  })

  statistics = statistics.sort_values(
    by="Missing (%)",
    ascending=False
  ).reset_index(drop=True)

  return statistics

# Calculates the effect of data cleaning
def CleaningStatistics(cleaning_counts, features):

  # Sum measurement counts across all patients
  existing_counts, corrected_counts, removed_counts = np.sum(
    cleaning_counts,
    axis=0
  )

  total_existing = existing_counts.sum()
  total_removed = removed_counts.sum()
  total_corrected = corrected_counts.sum()

  print(f"Original observations: {total_existing:,}")
  print(f"Removed observations: {total_removed:,}")
  print(f"Corrected observations: {total_corrected:,}")

  print(f"Total data loss: {total_removed / total_existing * 100:.4f}%")
  print(f"Data retained: {(1 - total_removed / total_existing) * 100:.4f}%")

  statistics = pd.DataFrame({
    "Variable": features,
    "Corrected": corrected_counts,
    "Removed": removed_counts
  })

  # Calculate percentage of existing measurements removed
  statistics["Removed (%)"] = np.divide(
    removed_counts,
    existing_counts,
    out=np.zeros(len(features), dtype=float),
    where=existing_counts > 0
  ) * 100

  # Include only variables affected by cleaning
  statistics = statistics[
    (statistics["Corrected"] > 0)
    | (statistics["Removed"] > 0)
  ].reset_index(drop=True)

  statistics = statistics.sort_values(
    by="Removed (%)",
    ascending=False
  ).reset_index(drop=True)

  return statistics

# Generates a table of the implemented data cleaning rules
def CleaningRulesTable(features):

  correction_rules = {
    "PaCO2": [
      ("[1, 10)", "Multiply by 10")
    ],
    "PaO2": [
      ("[1, 20)", "Multiply by 10")
    ],
    "pH": [
      ("(0.65, 0.8)", "Multiply by 10"),
      ("(65, 80)", "Multiply by 0.1"),
      ("(650, 800)", "Multiply by 0.01")
    ],
    "Temp": [
      ("(95, 113)", "Fahrenheit to Celsius")
    ]
  }

  statistics = []

  for feature in sorted(features):

    # Include only variables with cleaning rules
    if feature not in REMOVAL_RULES and feature not in correction_rules:
      continue

    lower, upper = REMOVAL_RULES.get(
      feature, (None, None)
    )

    corrections = correction_rules.get(
      feature, [("--", "--")]
    )

    for interval, operation in corrections:

      statistics.append({
        "Variable": feature,
        "Lower bound": lower if lower is not None else "--",
        "Upper bound": upper if upper is not None else "--",
        "Correction interval": interval,
        "Correction": operation
      })

  return pd.DataFrame(statistics)
