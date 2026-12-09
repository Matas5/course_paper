from pathlib import Path

import numpy as np
import pandas as pd

from physionet_cleaning import CleanMeasurements

FEATURES = [
    "DiasABP", "HR", "Na", "Lactate", "NIDiasABP",
    "PaO2", "WBC", "pH", "Albumin", "ALT",
    "Glucose", "SaO2", "Temp", "AST", "Bilirubin",
    "HCO3", "BUN", "RespRate", "Mg", "HCT",
    "SysABP", "FiO2", "K", "GCS", "Cholesterol",
    "NISysABP", "TroponinT", "MAP", "TroponinI",
    "PaCO2", "Platelets", "Urine", "NIMAP",
    "Creatinine", "ALP"
]

# Measurement units according to PhysioNet 2012 documentation
FEATURE_UNITS = {
  "Albumin": "g/dL",
  "ALP": "IU/L",
  "ALT": "IU/L",
  "AST": "IU/L",
  "Bilirubin": "mg/dL",
  "BUN": "mg/dL",
  "Cholesterol": "mg/dL",
  "Creatinine": "mg/dL",
  "DiasABP": "mmHg",
  "FiO2": "Fraction",
  "GCS": "Score",
  "Glucose": "mg/dL",
  "HCO3": "mmol/L",
  "HCT": "%",
  "HR": "bpm",
  "K": "mEq/L",
  "Lactate": "mmol/L",
  "Mg": "mmol/L",
  "MAP": "mmHg",
  "Na": "mEq/L",
  "NIDiasABP": "mmHg",
  "NIMAP": "mmHg",
  "NISysABP": "mmHg",
  "PaCO2": "mmHg",
  "PaO2": "mmHg",
  "pH": "--",
  "Platelets": "cells/nL",
  "RespRate": "breaths/min",
  "SaO2": "%",
  "SysABP": "mmHg",
  "Temp": "°C",
  "TroponinI": "µg/L",
  "TroponinT": "µg/L",
  "Urine": "mL",
  "WBC": "cells/nL"
}

# expected output tensor: (4000, 48, 35) (number of patients, number of hours per patient, number of variables/streams)

# default arguments are one hour intervals and the kept measurement is "last"
# larger intervals reduce sparcity, but sacrifice temporal information
def load_patient(file_path, interval_size=60, keep_measurement="last", clean=True):

    df = pd.read_csv(file_path)

    # we split the time column into two columns 
    time = df["Time"].str.split(":", expand=True) 

    hours = time[0].astype(int)
    minutes = time[1].astype(int)

    # we convert the values to int and create "Minutes" column which measures total time in the ICU
    df["Minutes"] = hours * 60 + minutes

    # do the same for hours (round)
    df["Hour"] = df["Minutes"] // interval_size

    num_intervals = 48 * 60 // interval_size

    # Keep selected features and hours. May be moot, but we do it just for safety.
    df = df[df["Parameter"].isin(FEATURES)]
    df = df[df["Hour"].between(0, num_intervals - 1)]

    # Apply data cleaning before aggregation
    if clean:
      df = CleanMeasurements(df)
    
    # Replace missing-value indicators
    df["Value"] = df["Value"].replace(-1, np.nan)
    
    # Retain only valid observations for aggregation
    df = df.dropna(subset=["Value"])

    # Sort measurements chronologically
    df = df.sort_values("Minutes", kind="stable")

    # Keep the last measurement per variable per hour. 
    if keep_measurement in ("first", "last"):
        df = df.drop_duplicates(
            subset=["Hour", "Parameter"],
            keep=keep_measurement
        )
    
    elif keep_measurement == "mean":
        df = df.groupby(
            ["Hour", "Parameter"],
            as_index=False
        )["Value"].mean()
    
    else:
        raise ValueError(
            "keep_measurement must be 'first', 'last', or 'mean'"
        )

    # Convert from long to wide format. Automatically inserts NaN where a measurement is not available
    df = df.pivot(
        index="Hour",
        columns="Parameter",
        values="Value"
    )

    # Ensure every patient has the same dimensions. Insert NaN where missing.
    df = df.reindex(
        index=range(num_intervals),
        columns=FEATURES
    )

    # convert dataframe to numpy array. Can experiment later with lower precision, but this may be needed after normalization 
    return df.to_numpy(dtype=np.float32)


def load_dataset(directories, interval_size=60, keep_measurement="last", clean=True):

  patients = []
  patient_ids = []

  for directory in directories:
    files = sorted(Path(directory).glob("*.txt"))
    # patient ID is the file name
    for file in files:
      patients.append(
        load_patient(file, interval_size, keep_measurement, clean=clean))
      patient_ids.append(file.stem)

  # combines into a three dimensional array
  data = np.stack(patients, axis=0)

  return data, patient_ids

# boolean observation mask 
def create_observation_mask(data):
    return (~np.isnan(data)).astype(int)