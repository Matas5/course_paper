
from physionet_loader import load_dataset

from pathlib import Path
import numpy as np
import pandas as pd


def RawMeasurementStatistics(directories, features):

  # will store one NumPy array per patient, with the count of measurements for each variable
  patient_counts = []

  for directory in directories:
    files = sorted(Path(directory).glob("*.txt"))

    for file in files:
      df = pd.read_csv(file)

      time = df["Time"].str.split(":", expand=True)
      
      df["Minutes"] = (
        time[0].astype(int) * 60
        + time[1].astype(int)
      )
      # only includes the data that we actually used (up to 48 hours). May change if I change the interval size. 
      df = df[df["Minutes"].between(0, 2879)]

      # only selects variables that are in "features"
      df = df[df["Parameter"].isin(features)]

      # Excludes NaN and negative values
      df = df[df["Value"].notna()]
      df = df[df["Value"] != -1]

      # counts the count of each variable
      counts = df["Parameter"].value_counts()

      # includes variables that had a count of 0
      counts = counts.reindex(features, fill_value=0)

      patient_counts.append(counts.to_numpy())

  # combines the patients into one array
  counts = np.stack(patient_counts, axis=0)

  print("Patients processed:", counts.shape[0])
  print("Variables:", counts.shape[1])

  statistics = pd.DataFrame({
    "Variable": features,
    "Mean": np.mean(counts, axis=0),
    # "SD": np.std(counts, axis=0),
    "Median": np.median(counts, axis=0),
    "Min": np.min(counts, axis=0),
    "Max": np.max(counts, axis=0),
    #"Total": np.sum(counts, axis=0)
  })

  statistics = statistics.sort_values(
    by="Mean",
    ascending=False
  ).reset_index(drop=True)

  return statistics


def DiscretizationStatistics(directories, interval_sizes):
  statistics = []

  for interval_size in interval_sizes:
    data, patient_ids = load_dataset(
      directories,
      interval_size,
      "last"
    )

    missing_ratio = np.isnan(data).mean()

    statistics.append({
      "Bin size (min)": interval_size,
      "Time steps": data.shape[1],
      "Entries per patient": data.shape[1] * data.shape[2],
      "Missingness (%)": missing_ratio * 100
    })

    print(
      f"Bin size: {interval_size:3} min | "
      f"Shape: {data.shape} | "
      f"Missingness: {missing_ratio:.2%}"
    )

  return pd.DataFrame(statistics)
