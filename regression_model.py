# Selene AIA EVA Future Oxygen Forecast System
# This system predicts future oxygen consumption using NASA telemetry data
# It forecasts oxygen usage 10 minutes ahead using linear regression
# It returns a structured prompt ready for LangChain


# Import json to read NASA telemetry file
import json

# Import numpy to handle numerical arrays
import numpy as np

# Import deque to store rolling oxygen history
from collections import deque

# Import LinearRegression for time based forecasting
from sklearn.linear_model import LinearRegression


# Configuration values
# How many minutes ahead we want to predict oxygen usage
FORECAST_MINUTES_AHEAD = 10

# Minimum number of data points required before forecasting
MIN_HISTORY_POINTS = 5

# Maximum history size stored in memory
HISTORY_WINDOW = 100


# This class stores past oxygen data over time
# It keeps track of elapsed time and oxygen consumption rate
class OxygenHistory:

    # Constructor creates two rolling lists
    def __init__(self, maxlen=HISTORY_WINDOW):
        self.times = deque(maxlen=maxlen)     # stores time values
        self.rates = deque(maxlen=maxlen)     # stores oxygen rates

    # This method adds a new telemetry sample
    def add_sample(self, elapsed_time, oxy_rate):
        self.times.append(elapsed_time)
        self.rates.append(oxy_rate)

    # This checks if we have enough data to make prediction
    def ready(self):
        return len(self.times) >= MIN_HISTORY_POINTS

    # Converts stored lists into numpy arrays for regression
    def get_arrays(self):
        X = np.array(self.times).reshape(-1, 1)   # time becomes feature
        y = np.array(self.rates)                  # oxygen rate is target
        return X, y


# This function loads the NASA JSON telemetry file
def load_telemetry(path):
    with open(path, "r") as file:
        return json.load(file)


# This function predicts future oxygen rate
# It uses time as input and oxygen rate as output
def forecast_oxygen_rate(history, minutes_ahead):

    # Get time and oxygen arrays
    X, y = history.get_arrays()

    # Create regression model
    model = LinearRegression()

    # Train model on historical data
    model.fit(X, y)

    # Get last recorded time
    last_time = X[-1][0]

    # Calculate future time in seconds
    future_time = last_time + (minutes_ahead * 60)

    # Predict oxygen rate at future time
    predicted_rate = model.predict([[future_time]])[0]

    # Prevent negative oxygen prediction
    return max(predicted_rate, 0.01)


# This function calculates remaining oxygen time
# It combines primary and secondary oxygen storage
def calculate_remaining(eva_data, rate):

    # Add both oxygen tanks together
    total_oxygen = (
        eva_data["oxy_pri_storage"] +
        eva_data["oxy_sec_storage"]
    )

    # Remaining minutes equals total oxygen divided by rate
    remaining_minutes = total_oxygen / rate

    return total_oxygen, remaining_minutes


# This function creates a structured prompt for LangChain
def generate_prompt(full_data, eva_id,
                    current_rate, predicted_rate,
                    remaining_now, remaining_future):

    # Extract EVA specific telemetry
    eva = full_data["telemetry"][eva_id]

    # Extract global error flags
    errors = full_data["error"]

    # Return formatted mission report text
    return f"""
You are Selene AIA, an EVA mission safety AI.

EVA: {eva_id.upper()}

Current Oxygen Consumption: {current_rate:.4f} L per minute
Predicted Oxygen Consumption in 10 minutes: {predicted_rate:.4f} L per minute

Remaining Oxygen using Current Rate: {remaining_now:.1f} minutes
Remaining Oxygen using Predicted Rate: {remaining_future:.1f} minutes

Heart Rate: {eva['heart_rate']} beats per minute
Temperature: {eva['temperature']} degrees Celsius
Suit Pressure Total: {eva['suit_pressure_total']} psi
Suit CO2 Pressure: {eva['suit_pressure_co2']}

System Errors:
Oxygen Error: {errors['oxy_error']}
Scrubber Error: {errors['scrubber_error']}
Fan Error: {errors['fan_error']}
Power Error: {errors['power_error']}

Provide a concise operational safety recommendation.
"""


# This is the main pipeline that runs everything
def oxygen_forecast_pipeline(telemetry_path,
                             eva_id="eva1",
                             history=None):

    # Load full NASA telemetry data
    full_data = load_telemetry(telemetry_path)

    # Extract selected EVA data
    eva_data = full_data["telemetry"][eva_id]

    # Get current oxygen rate from telemetry
    current_rate = eva_data["oxy_consumption"]

    # Get elapsed mission time
    elapsed_time = eva_data["eva_elapsed_time"]

    # Store this telemetry sample into history
    history.add_sample(elapsed_time, current_rate)

    # If not enough data collected yet return message
    if not history.ready():
        return {"message": "Waiting for more telemetry data..."}

    # Predict oxygen rate in the future
    predicted_rate = forecast_oxygen_rate(
        history,
        FORECAST_MINUTES_AHEAD
    )

    # Calculate remaining oxygen using current rate
    total_oxygen, remaining_now = calculate_remaining(
        eva_data,
        current_rate
    )

    # Calculate remaining oxygen using predicted rate
    _, remaining_future = calculate_remaining(
        eva_data,
        predicted_rate
    )

    # Generate LangChain ready prompt
    prompt = generate_prompt(
        full_data,
        eva_id,
        current_rate,
        predicted_rate,
        remaining_now,
        remaining_future
    )

    # Return structured result
    return {
        "current_rate": current_rate,
        "predicted_rate": predicted_rate,
        "remaining_now": remaining_now,
        "remaining_future": remaining_future,
        "prompt": prompt
    }


# This block runs only when script is executed directly
if __name__ == "__main__":

    # Create oxygen history object
    history = OxygenHistory()

    # Simulate multiple telemetry updates
    for _ in range(6):
        result = oxygen_forecast_pipeline(
            "EVA.json",
            "eva1",
            history
        )

    # Print final mission report
    print("\nSELENE AIA OXYGEN FORECAST REPORT\n")

    if "prompt" in result:
        print("Current Rate:", round(result["current_rate"], 4), "L per minute")
        print("Predicted Rate:", round(result["predicted_rate"], 4), "L per minute")
        print("Remaining Now:", round(result["remaining_now"], 1), "minutes")
        print("Remaining Future:", round(result["remaining_future"], 1), "minutes")

        print("\nGenerated LangChain Prompt\n")
        print(result["prompt"])
    else:
        print(result["message"])
