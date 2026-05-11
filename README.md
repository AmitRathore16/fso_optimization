# FSO Attenuation Prediction System

A Python-based system to predict Free Space Optics (FSO) attenuation using real-time weather data from the OpenWeatherMap API and atmospheric scattering models (Kruse and Kim).

## Features
- **Weather Integration:** Fetches visibility, temperature, humidity, and more via OpenWeatherMap.
- **Kruse & Kim Models:** Implements standard atmospheric attenuation formulas.
- **CLI Tool:** Quick predictions and forecast plotting from the terminal.
- **Streamlit Dashboard:** Interactive web interface with trend graphs and CSV export.
- **Database Logging:** Automatically logs all predictions to a local SQLite database.

## Folder Structure
```
api/          # Weather API client
models/       # Attenuation models (Kruse, Kim)
utils/        # Data management (SQLite, CSV)
data/         # Local database and export files
main.py       # CLI interface
app.py        # Streamlit dashboard
```

## Setup Instructions

1. **Clone the repository** (or navigate to the folder).
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure API Key:**
   - Create a `.env` file (copied from `.env.example`).
   - Add your [OpenWeatherMap API Key](https://openweathermap.org/api).
   ```
   OPENWEATHER_API_KEY=your_actual_key_here
   ```

## Usage

### CLI Interface
Get current attenuation and 24h forecast for a city:
```bash
python main.py --city "London"
```
Or using coordinates:
```bash
python main.py --coords 51.5074 -0.1278
```

### Streamlit Dashboard
Launch the interactive web UI:
```bash
streamlit run app.py
```

## Models Used

### Kruse Model
Formula: $\gamma = \frac{3.91}{V} (\frac{550}{\lambda})^{-q}$
Used for general visibility conditions.

### Kim Model
Alternative scattering coefficient logic, often more accurate for low visibility/fog.
