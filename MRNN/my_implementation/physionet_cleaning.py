
import numpy as np
import pandas as pd

# Physiological bounds from Johnson's implementation
# None means that no corresponding bound is defined
REMOVAL_RULES = {
  "DiasABP": (1, 200),
  "SysABP": (1, None),
  "MAP": (1, None),
  "NIDiasABP": (1, None),
  "NISysABP": (1, None),
  "NIMAP": (1, None),
  "HR": (1, 299),
  "PaCO2": (1, None),
  "PaO2": (1, None),
  "pH": (6.5, 8.0),
  "Temp": (25, 45),
  "RespRate": (1, None),
  "WBC": (1, None),
  "Weight": (35, 299)
}


def CleanDataset(data, features):

  # Create a copy to preserve the original dataset
  cleaned_data = data.copy()

  cleaning_report = []

  for i, feature in enumerate(features):

    # Select all measurements of the current variable
    values = cleaned_data[:, :, i]

    # Save values before cleaning for comparison
    original = values.copy()

    # ---------------------- Correction rules for the variables ----------------------
    
    # convert likely Oxygen and CO2 mistakes
    if feature == "PaCO2":
      mask = (values >= 1) & (values < 10)
      values[mask] *= 10
      
    elif feature == "PaO2":
      mask = (values >= 1) & (values < 20)
      values[mask] *= 10

    # convert blood pH comma mistakes
    elif feature == "pH":
      mask = (values > 0.65) & (values < 0.8)
      values[mask] *= 10

      mask = (values > 65) & (values < 80)
      values[mask] *= 0.1

      mask = (values > 650) & (values < 800)
      values[mask] *= 0.01

    # convert fahrenheit to celsius 
    elif feature == "Temp":
      mask = (values > 95) & (values < 113)
      values[mask] = (values[mask] - 32) * 5 / 9

    # --------------------- Removal rules for the variables --------------------------

    if feature in REMOVAL_RULES:

      lower, upper = REMOVAL_RULES[feature]

      if lower is not None:
        values[values < lower] = np.nan

      if upper is not None:
        values[values > upper] = np.nan

    # -------------------------  ------------------------

    # mistakes that were corrected
    corrected = (
      ~np.isnan(original)
      & ~np.isnan(values)
      & (original != values)
    )

    # mistakes that were removed
    removed = (
      ~np.isnan(original)
      & np.isnan(values)
    )

    cleaning_report.append({
      "Variable": feature,
      "Corrected": np.sum(corrected),
      "Removed": np.sum(removed),
      # "Missing before (%)": np.isnan(original).mean() * 100,
      # "Missing after (%)": np.isnan(values).mean() * 100
    })

  cleaning_report = pd.DataFrame(cleaning_report)

  return cleaned_data, cleaning_report


def CleanValues(values, feature):
  values = values.astype(float, copy=True)

  values[values == -1] = np.nan

  # Correction rules
  if feature == "PaCO2":
    mask = (values >= 1) & (values < 10)
    values[mask] *= 10

  elif feature == "PaO2":
    mask = (values >= 1) & (values < 20)
    values[mask] *= 10

  elif feature == "pH":
    mask = (values > 0.65) & (values < 0.8)
    values[mask] *= 10

    mask = (values > 65) & (values < 80)
    values[mask] *= 0.1

    mask = (values > 650) & (values < 800)
    values[mask] *= 0.01

  elif feature == "Temp":
    mask = (values > 95) & (values < 113)
    values[mask] = (values[mask] - 32) * 5 / 9

  # Removal rules
  if feature in REMOVAL_RULES:
    lower, upper = REMOVAL_RULES[feature]

    if lower is not None:
      values[values < lower] = np.nan

    if upper is not None:
      values[values > upper] = np.nan

  return values


def CleanMeasurements(df):
  df = df.copy()

  df["Value"] = df["Value"].astype(float)

  for feature in df["Parameter"].unique():
    mask = df["Parameter"] == feature

    df.loc[mask, "Value"] = CleanValues(
      df.loc[mask, "Value"].to_numpy(),
      feature
    )

  return df