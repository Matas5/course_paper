from pathlib import Path

import numpy as np
import pandas as pd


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

NUM_HOURS = 48

# expected output tensor: (4000, 48, 35) (number of patients, number of hours per patient, number of variables/streams)

def load_patient(file_path):

    df = pd.read_csv(file_path)

    # we split the time column into two columns 
    time = df["Time"].str.split(":", expand=True) 

    hours = time[0].astype(int)
    minutes = time[1].astype(int)

    # we convert the values to int and create "Minutes" column which measures total time in the ICU
    df["Minutes"] = hours * 60 + minutes

    # do the same for hours (round)
    df["Hour"] = df["Minutes"] // 60
    
    # there is posibility to experiment with different time intervals, not just hours, some measurements are more abundant than one hour.
    # df["Interval"] = df["Minutes"] // interval size

    # Keep selected features and hours. May be moot, but we do it just for safety.
    df = df[df["Parameter"].isin(FEATURES)]
    df = df[df["Hour"].between(0, NUM_HOURS - 1)]

    # Replace missing-value indicators with NaN (most of them don't have -1, but are just missing from the dataset, but this cleans up the few that exist)
    df["Value"] = df["Value"].replace(-1, np.nan)

    # Sort measurements chronologically
    df = df.sort_values("Minutes", kind="stable")

    # Keep the last measurement per variable per hour. 
    df = df.drop_duplicates(
        subset=["Hour", "Parameter"],
        keep="last"
    )
    # there is value in trying to experiment with keeping the first or the mean measurement of the hour/interval. 

    # Convert from long to wide format. Automatically inserts NaN where a measurement is not available
    df = df.pivot(
        index="Hour",
        columns="Parameter",
        values="Value"
    )

    # Ensure every patient has the same dimensions. Insert NaN where missing.
    df = df.reindex(
        index=range(NUM_HOURS),
        columns=FEATURES
    )

    # convert dataframe to numpy array. Can experiment later with lower precision, but this may be needed after normalization 
    return df.to_numpy(dtype=np.float32)


def load_dataset(directories):

  patients = []
  patient_ids = []

  for directory in directories:
    files = sorted(Path(directory).glob("*.txt"))
    # patient ID is the file name
    for file in files:
      patients.append(load_patient(file))
      patient_ids.append(file.stem)

  # combines into a three dimensional array
  data = np.stack(patients, axis=0)

  return data, patient_ids