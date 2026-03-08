# ==========================================
# Selene AIA EVA Oxygen Forecast System
# Full SQL Historical Load + Live Graph
# ==========================================


# Import SQLite library to read data from database
import sqlite3

# Import json to convert stored JSON text into Python dictionary
import json

# Import numpy for numerical array handling (needed for regression)
import numpy as np

# Import deque to store rolling telemetry history efficiently
from collections import deque

# Import Linear Regression model from scikit-learn
from sklearn.linear_model import LinearRegression

# Import matplotlib to visualize oxygen trend
import matplotlib.pyplot as plt

# Import time module to pause loop execution
import time


# ==========================================
# Configuration Section
# ==========================================

# Path to the SQLite database file
DB_PATH = "sample.db"

# Number of minutes ahead to predict oxygen usage
FORECAST_MINUTES_AHEAD = 10

# Minimum number of data points required before running regression
MIN_HISTORY_POINTS = 5

# Maximum number of historical samples to store in memory
HISTORY_WINDOW = 500

# Which astronaut's telemetry we are analyzing
EVA_ID = "eva1"


# ==========================================
# Oxygen History Storage Class
# ==========================================

class OxygenHistory:

    # Constructor initializes memory buffers
    def __init__(self, maxlen=HISTORY_WINDOW):

        # Store elapsed mission time values
        self.times = deque(maxlen=maxlen)

        # Store oxygen consumption rates
        self.rates = deque(maxlen=maxlen)

        # Used to prevent duplicate rows from being added
        self.last_timestamp = None


    # Add new telemetry sample into history
    def add_sample(self, timestamp, elapsed_time, oxy_rate):

        # If timestamp hasn't changed, ignore (prevents duplicates)
        if self.last_timestamp == timestamp:
            return

        # Update last seen timestamp
        self.last_timestamp = timestamp

        # Store elapsed mission time
        self.times.append(elapsed_time)

        # Store oxygen consumption rate
        self.rates.append(oxy_rate)


    # Check if enough data exists to run regression
    def ready(self):
        return len(self.times) >= MIN_HISTORY_POINTS


    # Convert stored lists into numpy arrays for regression
    def get_arrays(self):

        # Reshape times into column format (required by sklearn)
        X = np.array(self.times).reshape(-1, 1)

        # Oxygen rates become target variable
        y = np.array(self.rates)

        return X, y


# ==========================================
# Automatically Detect Correct Telemetry Column
# ==========================================

def detect_telemetry_column(cursor):

    # Ask SQLite for all column information in telemetry table
    cursor.execute("PRAGMA table_info(telemetry)")

    # Fetch all column definitions
    columns = cursor.fetchall()

    # Loop through each column
    for col in columns:

        # Column name is second item in tuple
        col_name = col[1]

        # If column contains EVA_ID (example: eva1:telemetry)
        if EVA_ID in col_name:
            return col_name

    # If no matching column found, raise error
    raise Exception(f"No telemetry column found containing '{EVA_ID}'")


# ==========================================
# Load All Historical Telemetry at Startup
# ==========================================

def load_all_telemetry(history):

    # Connect to database
    conn = sqlite3.connect(DB_PATH)

    # Create database cursor
    cursor = conn.cursor()

    # Detect correct telemetry column automatically
    telemetry_column = detect_telemetry_column(cursor)

    # Select all telemetry rows ordered by time
    cursor.execute(f"""
        SELECT timestamp, `{telemetry_column}`
        FROM telemetry
        ORDER BY timestamp ASC
    """)

    # Fetch all rows
    rows = cursor.fetchall()

    # Close database connection
    conn.close()

    # Process each row
    for row in rows:

        # Extract timestamp
        timestamp = row[0]

        # Convert JSON text into Python dictionary
        telemetry_json = json.loads(row[1])

        # Some databases wrap telemetry inside "data" key
        if "data" in telemetry_json:
            eva_data = telemetry_json["data"]
        else:
            eva_data = telemetry_json

        # Store into history buffer
        history.add_sample(
            timestamp,
            eva_data["eva_elapsed_time"],
            eva_data["oxy_consumption"]
        )

    # Return number of loaded rows
    return len(rows)


# ==========================================
# Load Most Recent Telemetry Row
# ==========================================

def load_latest_telemetry():

    # Connect to database
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Detect correct telemetry column
    telemetry_column = detect_telemetry_column(cursor)

    # Select most recent row only
    cursor.execute(f"""
        SELECT timestamp, `{telemetry_column}`
        FROM telemetry
        ORDER BY timestamp DESC
        LIMIT 1
    """)

    # Fetch single row
    row = cursor.fetchone()

    # Close database connection
    conn.close()

    # If no data found
    if row is None:
        raise Exception("No telemetry data found")

    # Extract timestamp
    timestamp = row[0]

    # Convert JSON text to dictionary
    telemetry_json = json.loads(row[1])

    # Extract inner data if wrapped
    if "data" in telemetry_json:
        eva_data = telemetry_json["data"]
    else:
        eva_data = telemetry_json

    return timestamp, eva_data


# ==========================================
# Perform Linear Regression Forecast
# ==========================================

def forecast_oxygen_rate(history):

    # Get time (X) and oxygen rate (y)
    X, y = history.get_arrays()

    # Create linear regression model
    model = LinearRegression()

    # Train model on historical data
    model.fit(X, y)

    # Get latest elapsed time
    last_time = X[-1][0]

    # Calculate future time (10 minutes ahead)
    future_time = last_time + (FORECAST_MINUTES_AHEAD * 60)

    # Predict oxygen consumption at future time
    predicted_rate = model.predict([[future_time]])[0]

    # Prevent negative oxygen prediction
    return max(predicted_rate, 0.01)


# ==========================================
# Calculate Remaining Oxygen Duration
# ==========================================

def calculate_remaining(eva_data, rate):

    # Add primary and secondary oxygen tanks
    total_oxygen = (
        eva_data["oxy_pri_storage"] +
        eva_data["oxy_sec_storage"]
    )

    # Calculate how many minutes oxygen will last
    remaining_minutes = total_oxygen / rate

    return total_oxygen, remaining_minutes


# ==========================================
# MAIN PROGRAM EXECUTION
# ==========================================

if __name__ == "__main__":

    # Create history object
    history = OxygenHistory()

    print("\nLoading historical telemetry from database...\n")

    # Load full historical dataset
    count = load_all_telemetry(history)

    print(f"Loaded {count} historical rows.")
    print(f"History size: {len(history.times)}\n")


    # Configure dark theme graph
    plt.style.use("dark_background")

    # Enable interactive plotting
    plt.ion()

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(10, 5))

    # Create empty line for actual oxygen data
    line_actual, = ax.plot([], [], label="Actual O2 Rate")

    # Create dashed line for predicted projection
    line_predicted, = ax.plot([], [], linestyle="--", label="Predicted Projection")

    # Label graph axes
    ax.set_xlabel("Elapsed Time (seconds)")
    ax.set_ylabel("Oxygen Consumption (L/min)")
    ax.set_title("Selene AIA Oxygen Consumption Forecast")
    ax.legend()

    print("\nStarting Live Monitoring...\n")


    # Infinite real-time monitoring loop
    while True:

        # Load newest telemetry row
        timestamp, eva_data = load_latest_telemetry()

        # Add sample to memory buffer
        history.add_sample(
            timestamp,
            eva_data["eva_elapsed_time"],
            eva_data["oxy_consumption"]
        )

        print("\n====================================")
        print("SELENE AIA OXYGEN FORECAST REPORT")
        print("====================================")

        # Only run regression if enough data
        if history.ready():

            # Predict future oxygen rate
            predicted_rate = forecast_oxygen_rate(history)

            # Calculate remaining oxygen (current rate)
            total_oxygen, remaining_now = calculate_remaining(
                eva_data,
                eva_data["oxy_consumption"]
            )

            # Calculate remaining oxygen (future predicted rate)
            _, remaining_future = calculate_remaining(
                eva_data,
                predicted_rate
            )

            # Print forecast results
            print("Current Rate:", round(eva_data["oxy_consumption"], 4), "L/min")
            print("Predicted Rate:", round(predicted_rate, 4), "L/min")
            print("Remaining Now:", round(remaining_now, 1), "minutes")
            print("Remaining Future:", round(remaining_future, 1), "minutes")


            # Update graph with actual history
            times = list(history.times)
            rates = list(history.rates)

            line_actual.set_data(times, rates)

            # Draw projection line from last point into future
            future_time = times[-1] + (FORECAST_MINUTES_AHEAD * 60)

            line_predicted.set_data(
                [times[-1], future_time],
                [rates[-1], predicted_rate]
            )

            # Rescale graph
            ax.relim()
            ax.autoscale_view()

            # Redraw graph
            plt.draw()
            plt.pause(0.01)

        else:
            print("Collecting enough telemetry data...")

        # Wait 1 second before next update
        time.sleep(1)
