
import numpy as np


# if no parameters are provided the function calculates them from the data, otherwise it just normalizes the data. 
# each feature normalized independently, the resulting values are between (0, 1)
def MinMaxNormalization(data, parameters=None): 
  # axis 0 - 1200 patients
  # axis 1 - 48 time steps
  # axis 2 - 32 features
  if parameters is None:
    # calculates the max and min value for for all features across all given patients and time steps
    # ignores NaN
    min_val = np.nanmin(data, axis=(0, 1))
    max_val = np.nanmax(data, axis=(0, 1))

    scale = max_val - min_val + 1e-8

    # we store the parameters
    parameters = {
      "min": min_val,
      "max": max_val,
      "scale": scale
    }

  normalized_data = (
    (data - parameters["min"]) / parameters["scale"]
  )

  return normalized_data, parameters

# reverses the normalization
def InverseMinMaxNormalization(data, parameters):
  return data * parameters["scale"] + parameters["min"]


# each feature is normalizes according to the Z-normalization formula, resulting values can be large and negative (-50. +50)
def ZScoreNormalization(data, parameters=None):

  if parameters is None:
    # calculate the mean and standard deviation
    mean = np.nanmean(data, axis=(0, 1))
    std = np.nanstd(data, axis=(0, 1))

    # Prevent division by zero
    std = np.where(std == 0, 1, std)

    parameters = {
      "mean": mean,
      "std": std
    }

  normalized_data = (
    (data - parameters["mean"]) / parameters["std"]
  )

  return normalized_data, parameters

# reverses normalization
def InverseZScoreNormalization(data, parameters):
  return data * parameters["std"] + parameters["mean"]