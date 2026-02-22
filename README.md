# Selene AIA Oxygen Prediction and LLM Integration Module

## Overview

This module is part of the Selene Artificial Intelligence Assistant system. It predicts oxygen consumption during EVA missions and generates intelligent operational recommendations using a locally deployed large language model.

The system combines machine learning for numerical prediction and AI reasoning for contextual guidance. Its purpose is to transform raw telemetry data from the EVA suit and rover into meaningful, actionable insights that support astronaut safety and mission success.

The model runs locally to ensure low latency, reliability, and independence from internet connectivity.

---

## Sensor to Variable Mapping

The system receives telemetry from both EVA suit sensors and rover systems. Each physical sensor corresponds to a software variable used in prediction and reasoning.

### EVA Spacesuit Sensors

Oxygen Tank Sensor provides `oxygen_percentage`  
Oxygen Flow Sensor provides `oxygen_consumption_rate`  
Suit Temperature Sensor provides `suit_temperature`  
Suit Pressure Sensor provides `suit_pressure`  
Battery Monitoring Unit provides `battery_percentage`  

### Rover Systems

Wheel Encoder or Position Tracker provides `distance_traveled`  
Motion Analysis System provides `activity_level`  
LiDAR Scanner provides `terrain_difficulty`  
Mission Timer System provides `mission_time`  

### Telemetry System

All sensor data is collected by the Telemetry Stream Server.  
The Telemetry Stream Server formats the values into structured JSON telemetry data and sends them to the AIA module.

---

## Data Required

The system requires two categories of data.

### Historical Training Data

The file `eva_training_data.json` contains past mission records used to train the regression model.

Each record includes:

activity_level  
terrain_difficulty  
distance_traveled  
suit_temperature  
mission_time  
oxygen_rate  

This dataset allows the model to learn how mission conditions influence oxygen consumption.

### Live Telemetry Data

The file `live_telemetry.json` represents real-time mission conditions.

It includes:

oxygen_percentage  
oxygen_tank_capacity  
battery_percentage  
suit_temperature  
suit_pressure  
activity_level  
terrain_difficulty  
distance_traveled  
mission_time  

This data is used for real-time prediction and reasoning.

---

## How the System Works From Beginning to End

### Step 1: Model Training

The system loads historical mission data from `eva_training_data.json`.

The mission conditions are stored as input features.  
The oxygen consumption rate is stored as the target variable.

The Linear Regression model is trained using:

model.fit(X_train, y_train)

During training, the model learns a mathematical relationship of the form:

Oxygen Rate equals an intercept plus weighted contributions from activity level, terrain difficulty, distance traveled, suit temperature, and mission time.

This training phase determines the coefficients that best minimize prediction error.

---

### Step 2: Live Telemetry Input

After training, the system loads current mission data from `live_telemetry.json`.

These values simulate real-time sensor readings from the EVA suit and rover.

---

### Step 3: Oxygen Consumption Prediction

The regression model takes the following live inputs:

activity_level  
terrain_difficulty  
distance_traveled  
suit_temperature  
mission_time  

It applies the learned equation:

Oxygen Rate equals b0 plus b1 times Activity plus b2 times Terrain plus b3 times Distance plus b4 times Temperature plus b5 times Mission Time.

The output is:

Predicted oxygen consumption rate in liters per minute.

---

### Step 4: Remaining Oxygen Calculation

The system calculates remaining oxygen in liters using:

Remaining Oxygen equals oxygen_percentage divided by 100 multiplied by oxygen_tank_capacity.

Then it estimates remaining mission time:

Remaining Time equals Remaining Oxygen divided by Predicted Oxygen Rate.

This provides a real-time estimate of how long the astronaut can continue operating under current conditions.

---

### Mathematical Example

Assume live telemetry values:

Activity Level = 4  
Terrain Difficulty = 3  
Distance Traveled = 420 meters  
Suit Temperature = 27 degrees Celsius  
Mission Time = 95 minutes  

Assume the trained regression equation is:

Oxygen Rate = 0.4  
+ 0.2 × Activity  
+ 0.1 × Terrain  
+ 0.0005 × Distance  
+ 0.03 × Temperature  
+ 0.005 × Mission Time  

The contributions are:

| Variable        | Value | Contribution |
|-----------------|-------|-------------|
| Intercept       | —     | 0.4         |
| Activity        | 4     | 0.8         |
| Terrain         | 3     | 0.3         |
| Distance        | 420   | 0.21        |
| Temperature     | 27    | 0.81        |
| Mission Time    | 95    | 0.475       |

Total predicted oxygen rate ≈ 3.0 liters per minute.

If oxygen percentage is 42 percent and tank capacity is 60 liters:

Remaining Oxygen = 0.42 × 60 = 25.2 liters  
Remaining Time = 25.2 ÷ 3.0 = 8.4 minutes  

---

## Role of the Large Language Model

The large language model does not perform numerical prediction. Its role is reasoning and interpretation.

After the system calculates predicted oxygen consumption and remaining time, it builds a structured prompt containing:

oxygen level  
oxygen tank capacity  
predicted oxygen rate  
estimated remaining time  
battery level  
suit temperature  
suit pressure  
activity level  
terrain difficulty  
mission time  

This structured information is sent to the LLM through an HTTP API endpoint.

The LLM analyzes the mission context and generates a clear operational recommendation. For example, it may advise returning to base if oxygen time is critically low.

The model transforms raw telemetry and mathematical predictions into understandable mission guidance.

---

## Where the Data Is Sent

The structured mission prompt is sent to a large language model server through an HTTP API endpoint. The request includes the model name, the structured prompt, and generation parameters.

The server processes the request and returns a generated response. That response becomes the final operational advisory displayed to the astronaut.

---

## Final Output

The system produces three primary outputs:

Predicted oxygen consumption rate  
Estimated remaining oxygen time  
AI generated operational safety recommendation  

---

## Conclusion

This module demonstrates a complete integration of sensor telemetry, machine learning prediction, and large language model reasoning.

The regression model provides quantitative prediction.  
The large language model provides contextual interpretation.  

Together, they create an intelligent decision support system that enhances astronaut safety and mission awareness during EVA operations.
