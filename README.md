# OvAI - Menstrual Cycle Prediction Model

## Overview

OvAI is a deep learning-based menstrual cycle prediction system built with **Python** that uses LSTM (Long Short-Term Memory) neural networks to predict the next period start date based on historical cycle data. The model leverages Keras Tuner for hyperparameter optimization to achieve optimal prediction accuracy.

### Technology Stack
- **Language**: Python 3.7+
- **Deep Learning Framework**: TensorFlow/Keras
- **Hyperparameter Tuning**: Keras Tuner
- **Data Processing**: NumPy, Pandas
- **Visualization**: Matplotlib

## Features

- **LSTM-based Prediction**: Utilizes Bidirectional LSTM layers for accurate time-series forecasting
- **Hyperparameter Optimization**: Automated tuning using Keras Tuner with RandomSearch
- **High Accuracy**: Achieves a Mean Absolute Error (MAE) of approximately 2.5 days
- **Robust Loss Function**: Uses Huber loss for better handling of outliers
- **Scalable Architecture**: Supports batch normalization and dropout for improved generalization

## Model Architecture

The model consists of:
- **Input Layer**: Window size of 5 previous cycle lengths
- **Bidirectional LSTM Layers**: Two stacked layers with configurable units (32-128 and 16-64)
- **Batch Normalization**: Optional normalization after each LSTM layer
- **Dropout Layers**: Configurable dropout rates (0.1-0.5) to prevent overfitting
- **Dense Output Layer**: Single neuron for cycle length prediction

### Hyperparameters Tuned
- LSTM units for both layers
- Dropout rates
- Batch normalization inclusion
- Learning rate (1e-2, 5e-3, 1e-3, 5e-4)

## Requirements

```
tensorflow
keras
keras-tuner
numpy
pandas
scikit-learn
matplotlib
joblib
```

## Installation

1. Clone this repository or download the notebook
2. Install required packages:
```bash
pip install tensorflow keras keras-tuner numpy pandas scikit-learn matplotlib joblib
```

3. Mount Google Drive (if using Google Colab):
```python
from google.colab import drive
drive.mount('/content/drive')
```

## Usage

### Training the Model

The notebook includes automated hyperparameter tuning:

```python
# Build and tune the model
tuner = kt.RandomSearch(
    build_model,
    objective="val_mae",
    max_trials=20,
    executions_per_trial=1,
    directory="tuner_logs",
    project_name="cycle_lstm"
)

tuner.search(X_train, y_train, 
             validation_data=(X_val, y_val), 
             epochs=100,
             callbacks=[early_stop, reduce_lr])
```

### Making Predictions

To predict the next period date:

```python
# Input your last 3 period start dates
user_dates = ["2025-07-01", "2025-07-28", "2025-08-24"]
dates = [datetime.strptime(d, "%Y-%m-%d") for d in user_dates]

# Calculate cycle lengths
cycle_lengths = [(dates[i+1] - dates[i]).days for i in range(len(dates)-1)]

# Pad to required window size (5)
while len(cycle_lengths) < required_window_size:
    cycle_lengths.insert(0, int(np.mean(cycle_lengths)))

# Load model and scaler
scaler = joblib.load("model/scaler.save")
model = load_model("model/lstm_period_predictor_v2.h5")

# Prepare input and predict
X_input = np.array(cycle_input).reshape(1, required_window_size)
X_scaled = scaler.transform(X_input.reshape(-1, 1)).reshape(1, required_window_size, 1)
predicted_scaled = model.predict(X_scaled)
predicted_length = scaler.inverse_transform(predicted_scaled)[0][0]

# Calculate next period date
next_period_date = dates[-1] + pd.Timedelta(days=round(predicted_length))
print(f"🩸 Predicted next period start date: {next_period_date.strftime('%Y-%m-%d')} ({predicted_length:.2f} days)")
```

## Model Performance

- **Validation MAE**: ~0.067 (normalized)
- **Validation MAE (days)**: ~2.50 days
- **Best Configuration**: Automatically selected through hyperparameter tuning

### Visualization

The notebook includes visualization of actual vs predicted cycle lengths:

```python
plt.figure(figsize=(10, 5))
plt.plot(y_val_real, label="Actual Cycle Length")
plt.plot(y_pred_real, label="Predicted Cycle Length", linestyle='--')
plt.title("Actual vs Predicted Cycle Length")
plt.xlabel("Sample Index")
plt.ylabel("Cycle Length (days)")
plt.legend()
plt.grid(True)
plt.show()
```

## File Structure

```
OVAI MODEL/
├── ovAI(model).ipynb          # Main Jupyter notebook
├── model/
│   ├── lstm_period_predictor_v2.h5  # Trained model
│   ├── lstm_period_best_tuned.h5    # Best tuned model
│   └── scaler.save                   # Fitted scaler object
├── tuner_logs/                 # Keras Tuner logs
│   └── cycle_lstm/
└── README.md                   # This file
```

## Data Requirements

### Input Format
- Minimum 3 historical period start dates
- Dates should be in "YYYY-MM-DD" format
- Model automatically pads data if fewer than 5 cycles are available

### Data Preprocessing
- Cycle lengths are calculated from consecutive period dates
- Data is normalized using StandardScaler
- Window size: 5 previous cycles

## Dataset Details

### periodcycle.csv

The model is trained on the `periodcycle.csv` dataset, which contains comprehensive menstrual cycle tracking data.

#### Dataset Overview
- **Total Records**: 1,667 menstrual cycles
- **Data Source**: Natural Family Planning (NFP) study data
- **Format**: CSV (Comma-Separated Values)
- **File Size**: ~298 KB

#### Dataset Structure

The dataset contains **88 columns** tracking various aspects of menstrual cycles:

**Primary Cycle Information:**
- `ClientID`: Unique identifier for each participant
- `CycleNumber`: Sequential cycle number for each participant
- `LengthofCycle`: Duration of the menstrual cycle in days
- `MeanCycleLength`: Average cycle length for the participant
- `EstimatedDayofOvulation`: Predicted ovulation day within the cycle

**Fertility Indicators:**
- `CycleWithPeakorNot`: Binary indicator of peak fertility detection
- `FirstDayofHigh`: First day of high fertility
- `TotalNumberofHighDays`: Count of high fertility days
- `TotalNumberofPeakDays`: Count of peak fertility days
- `TotalDaysofFertility`: Total fertile window duration
- `LengthofLutealPhase`: Duration of luteal phase (post-ovulation)

**Menstruation Tracking:**
- `LengthofMenses`: Duration of menstrual bleeding
- `MeanMensesLength`: Average menstruation duration
- `MensesScoreDayOne` through `MensesScoreDayFifteen`: Daily bleeding intensity scores
- `TotalMensesScore`: Cumulative bleeding score
- `MeanBleedingIntensity`: Average bleeding intensity

**Demographic Information:**
- `Age`: Participant age
- `Height`: Height in inches
- `Weight`: Weight in pounds
- `BMI`: Body Mass Index
- `ReproductiveCategory`: Reproductive status classification

**Lifestyle & Health:**
- `NumberofDaysofIntercourse`: Sexual activity frequency
- `IntercourseInFertileWindow`: Intercourse during fertile period
- `Medvits`: Medication/vitamin usage indicator
- `MedvitexplainM`: Medication details

**Reproductive History:**
- `Numberpreg`: Number of pregnancies
- `Livingkids`: Number of living children
- `Miscarriages`: Number of miscarriages
- `Abortions`: Number of abortions
- `Breastfeeding`: Breastfeeding status

#### Key Features Used in Model

The LSTM model primarily utilizes:
1. **LengthofCycle**: Main target variable for prediction
2. **MeanCycleLength**: Historical average for context
3. **Temporal patterns**: Sequential cycle data for time-series learning

#### Data Characteristics

- **Cycle Length Range**: Typically 18-45 days
- **Participant Diversity**: Multiple cycles per participant (longitudinal data)
- **Data Quality**: Real-world tracking data with natural variations
- **Missing Values**: Some optional fields may contain missing data

#### Usage in Training

```python
# Example: Loading and preprocessing the dataset
import pandas as pd

# Load dataset
df = pd.read_csv('periodcycle.csv')

# Extract cycle lengths for each participant
cycle_data = df.groupby('ClientID')['LengthofCycle'].apply(list)

# Create sequences for LSTM training
# (See notebook for complete preprocessing pipeline)
```

#### Data Privacy & Ethics

- All personal identifiers have been anonymized
- Data collected with informed consent for research purposes
- Suitable for academic and educational use

## Training Details

### Optimization Strategy
- **Tuner**: RandomSearch with 20 trials
- **Objective**: Minimize validation MAE
- **Callbacks**:
  - Early stopping (monitors validation loss)
  - Learning rate reduction on plateau

### Loss Function
- **Huber Loss**: More robust to outliers than MSE
- **Metrics**: Mean Absolute Error (MAE)

## Limitations

- Requires at least 2-3 historical cycle dates for meaningful predictions
- Accuracy may vary for irregular cycles
- Predictions are based on historical patterns and may not account for external factors

## Future Improvements

- [ ] Incorporate additional features (age, lifestyle factors, symptoms)
- [ ] Multi-step ahead predictions
- [ ] Uncertainty quantification
- [ ] Mobile app integration
- [ ] Real-time model updates with new data

## Technical Notes

### Model Saving
The model is saved in HDF5 format. For newer Keras versions, consider using the native `.keras` format:
```python
model.save('my_model.keras')
```

### Google Colab Compatibility
The notebook is designed to run on Google Colab with GPU acceleration. Ensure you:
1. Mount Google Drive for persistent storage
2. Enable GPU runtime (Runtime → Change runtime type → GPU)

## License

This project is provided as-is for educational and research purposes.

## Acknowledgments

- Built with TensorFlow/Keras
- Hyperparameter tuning powered by Keras Tuner
- Visualization using Matplotlib

## Contact

For questions or contributions, please open an issue in the repository.

---

**Note**: This model is for educational purposes and should not replace professional medical advice. Always consult healthcare providers for medical concerns.
