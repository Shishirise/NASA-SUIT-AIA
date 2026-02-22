# The json module allows the program to read JSON formatted data files
import json

# NumPy is used to handle numerical data and convert lists into arrays
import numpy as np

# The requests library allows the program to send HTTP requests to an API server
import requests

# LinearRegression is imported to build a model that predicts oxygen consumption
from sklearn.linear_model import LinearRegression


# Function to load historical EVA mission data from a JSON file
def load_training_data(path):

    # Open the JSON file in read mode
    with open(path, "r") as file:

        # Convert JSON content into a Python dictionary
        data = json.load(file)["training_data"]

    # X will store mission feature values (inputs)
    X = []

    # y will store oxygen consumption rate values (target outputs)
    y = []

    # Loop through each mission record in the dataset
    for entry in data:

        # Add selected mission features to X
        X.append([
            entry["activity_level"],        # Physical effort level
            entry["terrain_difficulty"],    # Terrain complexity
            entry["distance_traveled"],     # Distance covered during EVA
            entry["suit_temperature"],      # Suit internal temperature
            entry["mission_time"]           # Duration of mission
        ])

        # Add oxygen consumption rate to y
        y.append(entry["oxygen_rate"])

    # Convert feature list and target list into NumPy arrays
    return np.array(X), np.array(y)


# Function to load current live telemetry data from JSON
def load_telemetry(path):

    # Open telemetry JSON file
    with open(path, "r") as file:

        # Return telemetry as dictionary
        return json.load(file)


# Load historical mission data for training
X_train, y_train = load_training_data("eva_training_data.json")

# Create a Linear Regression model object
model = LinearRegression()

# Train the model so it learns how mission conditions affect oxygen usage
model.fit(X_train, y_train)


# Load current EVA mission telemetry
telemetry = load_telemetry("live_telemetry.json")


# Predict oxygen consumption rate using live telemetry values
predicted_rate = model.predict([[
    telemetry["activity_level"],        # Current activity level
    telemetry["terrain_difficulty"],    # Current terrain difficulty
    telemetry["distance_traveled"],     # Distance traveled so far
    telemetry["suit_temperature"],      # Current suit temperature
    telemetry["mission_time"]           # Current mission time
]])[0]   # [0] extracts the single predicted number


# Get oxygen tank capacity from telemetry system
oxygen_tank_capacity = telemetry["oxygen_tank_capacity"]

# Calculate remaining oxygen in liters
remaining_liters = (telemetry["oxygen_percentage"] / 100) * oxygen_tank_capacity

# Estimate remaining oxygen time in minutes
remaining_time = remaining_liters / predicted_rate


# Create structured prompt that will be sent to the AI assistant
prompt = f"""
You are Selene AIA, an EVA mission assistant.

Telemetry:
Oxygen Level: {telemetry['oxygen_percentage']}%
Oxygen Tank Capacity: {oxygen_tank_capacity} liters
Predicted Oxygen Consumption Rate: {predicted_rate:.2f} L/min
Estimated Remaining Oxygen Time: {remaining_time:.1f} minutes
Battery Level: {telemetry['battery_percentage']}%
Suit Temperature: {telemetry['suit_temperature']}°C
Suit Pressure: {telemetry['suit_pressure']} psi
Activity Level: {telemetry['activity_level']}
Terrain Difficulty: {telemetry['terrain_difficulty']}
Mission Time: {telemetry['mission_time']} minutes

Provide a concise operational safety recommendation.
"""


# Send HTTP POST request to the LLM server API
response = requests.post(

    # API endpoint URL of the LLM server
    "API_endpoint_URL",

    # JSON body sent to the LLM server
    json={

        # Specifies which model to use
        "model": "llama3.1:8b",

        # The structured prompt that contains telemetry and predictions
        "prompt": prompt,

        # False means the response will be returned as one complete block
        "stream": False,

        # Additional generation parameters for the LLM
        "options": {

            # Temperature controls randomness of output
            # Lower value (0.3) = more focused and deterministic response
            "temperature": 0.3,

            # num_predict controls maximum number of tokens  generated
            # 200 means the response can be up to about 200 tokens long
            "num_predict": 200
        }
    }
)


# Print formatted EVA mission report
print("\nEVA SYSTEM REPORT\n")

# Display predicted oxygen consumption rate
print("Predicted Oxygen Consumption Rate:", round(predicted_rate, 2), "L/min")

# Display estimated remaining oxygen time
print("Estimated Remaining Oxygen Time:", round(remaining_time, 1), "minutes")

# Display LLM-generated operational recommendation
print("\nSelene AIA Recommendation:\n")
print(response.json()["response"])
