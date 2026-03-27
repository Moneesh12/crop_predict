# ============================================================
# SUC-SEED — AI Crop Yield Prediction
# Flask Backend — app.py
# Run: python app.py
# Then open: http://localhost:5000
# ============================================================

from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

app = Flask(__name__)

# ============================================================
# Load & Train Model on Startup
# ============================================================

print("[STARTUP] Loading dataset and training model...")

df = pd.read_csv('Custom_Crops_yield_Historical_Dataset.csv')
df.columns = df.columns.str.strip()

le_crop  = LabelEncoder()
le_state = LabelEncoder()
le_dist  = LabelEncoder()
df['Crop_enc']  = le_crop.fit_transform(df['Crop'])
df['State_enc'] = le_state.fit_transform(df['State Name'])
df['Dist_enc']  = le_dist.fit_transform(df['Dist Name'])

df['Temp_deviation']    = abs(df['Temperature_C'] - 25)
df['Rain_per_humidity'] = df['Rainfall_mm'] / (df['Humidity_%'] + 1)
df['Solar_temp_index']  = df['Solar_Radiation_MJ_m2_day'] * df['Temperature_C']
df['Decade']            = (df['Year'] // 10) * 10

FEATURE_COLS = [
    'Rainfall_mm', 'Temperature_C', 'Humidity_%',
    'Wind_Speed_m_s', 'Solar_Radiation_MJ_m2_day',
    'pH', 'Area_ha', 'Year',
    'Temp_deviation', 'Rain_per_humidity', 'Solar_temp_index', 'Decade',
    'Crop_enc', 'State_enc', 'Dist_enc'
]

X = df[FEATURE_COLS]
y = df['Yield_kg_per_ha'].clip(upper=df['Yield_kg_per_ha'].quantile(0.99))

X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

model_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler()),
    ('model',   RandomForestRegressor(n_estimators=100, max_depth=15,
                                       min_samples_leaf=3,
                                       random_state=42, n_jobs=-1))
])
model_pipe.fit(X_train, y_train)
print("[STARTUP] Model trained and ready!")

CROP_MEDIANS = df.groupby('Crop')['Yield_kg_per_ha'].median().to_dict()

FERTILIZER_TIPS = {
    'rice':     'Apply urea in 3 splits — basal, tillering, and panicle initiation.',
    'maize':    'Apply DAP at sowing + urea top-dress at knee height.',
    'chickpea': 'Low nitrogen needed — chickpea fixes its own. Focus on Phosphorus & Potassium.',
    'cotton':   'High Potassium demand — apply MOP (Muriate of Potash) at boll formation stage.'
}

GOVT_SCHEMES = [
    {'name': 'PM-KISAN', 'desc': '₹6,000/year direct income support for farmers'},
    {'name': 'Kisan Credit Card', 'desc': 'Crop loans at just 4% interest rate'},
    {'name': 'PM Fasal Bima', 'desc': 'Crop insurance against drought, flood & pest'},
    {'name': 'SMAM Scheme', 'desc': '50–80% subsidy on purchasing farm equipment'},
    {'name': 'eNAM Portal', 'desc': 'Sell your produce online at the best market price'},
]

# ============================================================
# Routes
# ============================================================

@app.route('/')
def index():
    crops  = sorted(df['Crop'].unique().tolist())
    states = sorted(df['State Name'].unique().tolist())
    return render_template('index.html', crops=crops, states=states)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    try:
        crop        = data['crop'].lower()
        state       = data['state']
        rainfall    = float(data['rainfall'])
        temperature = float(data['temperature'])
        humidity    = float(data['humidity'])
        ph          = float(data['ph'])
        area        = float(data['area'])
        year        = int(data.get('year', 2024))
        wind        = float(data.get('wind', 2.0))
        solar       = float(data.get('solar', 18))

        # Encode
        try:
            crop_enc  = int(le_crop.transform([crop])[0])
        except:
            return jsonify({'error': f"Crop '{crop}' not supported. Try: {list(le_crop.classes_)}"}), 400
        try:
            state_enc = int(le_state.transform([state])[0])
        except:
            state_enc = 0

        dist_enc       = 0
        temp_dev       = abs(temperature - 25)
        rain_humid     = rainfall / (humidity + 1)
        solar_temp_idx = solar * temperature
        decade         = (year // 10) * 10

        row = pd.DataFrame([{
            'Rainfall_mm': rainfall, 'Temperature_C': temperature,
            'Humidity_%': humidity, 'Wind_Speed_m_s': wind,
            'Solar_Radiation_MJ_m2_day': solar, 'pH': ph,
            'Area_ha': area, 'Year': year,
            'Temp_deviation': temp_dev, 'Rain_per_humidity': rain_humid,
            'Solar_temp_index': solar_temp_idx, 'Decade': decade,
            'Crop_enc': crop_enc, 'State_enc': state_enc, 'Dist_enc': dist_enc
        }])

        predicted_yield = float(model_pipe.predict(row)[0])
        crop_median     = CROP_MEDIANS.get(crop, predicted_yield)
        performance     = round((predicted_yield / crop_median - 1) * 100, 1)

        # Generate advice
        advice = []

        # pH
        if ph < 5.5:
            advice.append({'type': 'danger', 'msg': f'Soil pH {ph} is very acidic — apply agricultural lime immediately.'})
        elif ph < 6.5:
            advice.append({'type': 'warning', 'msg': f'Soil pH {ph} is slightly acidic — lime recommended to reach 6.5–7.0.'})
        elif ph > 8.0:
            advice.append({'type': 'danger', 'msg': f'Soil pH {ph} is too alkaline — add sulfur or organic compost.'})
        else:
            advice.append({'type': 'good', 'msg': f'Soil pH {ph} is in the optimal range ✓'})

        # Rainfall
        if rainfall < 400:
            advice.append({'type': 'danger', 'msg': f'Rainfall {rainfall}mm is low — drip or sprinkler irrigation is essential.'})
        elif rainfall > 1800:
            advice.append({'type': 'warning', 'msg': f'Rainfall {rainfall}mm is high — ensure field drainage channels are clear.'})
        else:
            advice.append({'type': 'good', 'msg': f'Rainfall {rainfall}mm is adequate for {crop.title()} ✓'})

        # Temperature
        if temperature > 38:
            advice.append({'type': 'danger', 'msg': f'Temperature {temperature}°C risks heat stress — consider shade nets or heat-tolerant varieties.'})
        elif temperature < 12:
            advice.append({'type': 'danger', 'msg': f'Temperature {temperature}°C risks frost damage — protect crops with mulching.'})
        else:
            advice.append({'type': 'good', 'msg': f'Temperature {temperature}°C is within safe growing range ✓'})

        return jsonify({
            'predicted_yield': round(predicted_yield),
            'historical_avg':  round(crop_median),
            'performance_pct': performance,
            'total_yield_kg':  round(predicted_yield * area),
            'fertilizer_tip':  FERTILIZER_TIPS.get(crop, 'Follow your state agriculture dept. guidelines.'),
            'advice':          advice,
            'govt_schemes':    GOVT_SCHEMES,
            'crop':            crop.title(),
            'state':           state,
            'area':            area
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("[SERVER] Starting SUC-SEED on http://localhost:5000")
    app.run(debug=True, port=5000)