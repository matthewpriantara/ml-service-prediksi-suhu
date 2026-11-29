import math
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

FEATURE_NAMES = [
    'Present_Tmax', 'Present_Tmin', 'LDAPS_RHmin', 'LDAPS_RHmax',
    'LDAPS_Tmax_lapse', 'LDAPS_Tmin_lapse', 'LDAPS_WS', 'LDAPS_LH',
    'LDAPS_CC1', 'LDAPS_CC2', 'LDAPS_CC3', 'LDAPS_CC4',
    'LDAPS_PPT1', 'LDAPS_PPT2', 'LDAPS_PPT3', 'LDAPS_PPT4',
    'lat', 'lon', 'DEM', 'Slope', 'Solar_radiation'
]

GEO_FIELDS = ('lat', 'lon', 'DEM', 'Slope')

PRESET_SCENARIOS = [
    {
        'id': 'normal_summer',
        'name': 'Musim Panas Normal (Stasiun 14)',
        'description': 'Kondisi hari musim panas tipikal Seoul dengan tutupan awan sedang.',
        'station': 14,
        'features': {
            'Present_Tmax': 29.9, 'Present_Tmin': 24.0,
            'LDAPS_RHmin': 63.0433, 'LDAPS_RHmax': 88.9382,
            'LDAPS_Tmax_lapse': 31.3482, 'LDAPS_Tmin_lapse': 25.9405,
            'LDAPS_WS': 10.7795, 'LDAPS_LH': 20.0418,
            'LDAPS_CC1': 0.3583, 'LDAPS_CC2': 0.7035,
            'LDAPS_CC3': 0.4413, 'LDAPS_CC4': 0.144,
            'LDAPS_PPT1': 0.0, 'LDAPS_PPT2': 0.0068,
            'LDAPS_PPT3': 0.0, 'LDAPS_PPT4': 0.0,
            'lat': 37.4967, 'lon': 126.927,
            'DEM': 30.968, 'Slope': 0.618,
            'Solar_radiation': 5365.0327
        }
    },
    {
        'id': 'heatwave',
        'name': 'Gelombang Panas Ekstrem (Stasiun 18)',
        'description': 'Suhu harian tinggi dengan radiasi matahari kuat.',
        'station': 18,
        'features': {
            'Present_Tmax': 34.0, 'Present_Tmin': 24.2,
            'LDAPS_RHmin': 49.6105, 'LDAPS_RHmax': 89.5323,
            'LDAPS_Tmax_lapse': 31.9462, 'LDAPS_Tmin_lapse': 24.2313,
            'LDAPS_WS': 5.3298, 'LDAPS_LH': 83.8723,
            'LDAPS_CC1': 0.3026, 'LDAPS_CC2': 0.1939,
            'LDAPS_CC3': 0.4537, 'LDAPS_CC4': 0.7634,
            'LDAPS_PPT1': 0.0, 'LDAPS_PPT2': 0.0,
            'LDAPS_PPT3': 0.0, 'LDAPS_PPT4': 0.253,
            'lat': 37.4832, 'lon': 127.024,
            'DEM': 56.4448, 'Slope': 1.2313,
            'Solar_radiation': 5771.6304
        }
    },
    {
        'id': 'rainy_overcast',
        'name': 'Hujan & Mendung Tebal (Stasiun 5)',
        'description': 'Curah hujan tinggi disertai kelembapan tinggi dan tutupan awan tebal.',
        'station': 5,
        'features': {
            'Present_Tmax': 26.0, 'Present_Tmin': 23.9,
            'LDAPS_RHmin': 76.5731, 'LDAPS_RHmax': 95.3108,
            'LDAPS_Tmax_lapse': 28.995, 'LDAPS_Tmin_lapse': 25.0252,
            'LDAPS_WS': 9.5023, 'LDAPS_LH': 62.9987,
            'LDAPS_CC1': 0.7802, 'LDAPS_CC2': 0.9354,
            'LDAPS_CC3': 0.5169, 'LDAPS_CC4': 0.6621,
            'LDAPS_PPT1': 5.289, 'LDAPS_PPT2': 21.6217,
            'LDAPS_PPT3': 0.0843, 'LDAPS_PPT4': 2.7889,
            'lat': 37.5507, 'lon': 127.135,
            'DEM': 35.038, 'Slope': 0.5055,
            'Solar_radiation': 5621.29
        }
    }
]


def load_model():
    """Load serialized RandomForestRegressor once at startup."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, '..', 'model', 'rf_seoul_model.model'),
        os.path.join(base_dir, 'rf_seoul_model.model'),
        'rf_seoul_model.model',
    ]
    for model_path in candidates:
        if os.path.exists(model_path):
            return joblib.load(model_path)
    raise FileNotFoundError('Model rf_seoul_model.model tidak ditemukan.')


def load_stations():
    """Load unique station coordinates (station 1-25) from reference dataset."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, '..', 'dataset', 'Bias_correction_ucl.csv'),
        os.path.join(base_dir, 'Bias_correction_ucl.csv'),
        'Bias_correction_ucl.csv',
    ]
    for csv_path in candidates:
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path, usecols=['station', *GEO_FIELDS])
            df = df.dropna(subset=['station']).drop_duplicates(subset=['station']).sort_values('station')
            return {
                int(row['station']): {
                    'station': int(row['station']),
                    'lat': round(float(row['lat']), 4),
                    'lon': round(float(row['lon']), 4),
                    'DEM': round(float(row['DEM']), 4),
                    'Slope': round(float(row['Slope']), 4),
                }
                for _, row in df.iterrows()
            }
    return {}


def compute_top_features(model, limit=5):
    """Extract top feature importances from tree-based model."""
    importances = getattr(model, 'feature_importances_', None)
    if importances is None:
        return []
    pairs = sorted(zip(FEATURE_NAMES, importances), key=lambda item: item[1], reverse=True)
    return [
        {'feature': name, 'importance': round(float(score), 4)}
        for name, score in pairs[:limit]
    ]


def classify_temperature(pred_value, present_tmax):
    """Map predicted temperature and delta to alert level, UI styling, and advice."""
    delta = round(pred_value - present_tmax, 2)
    if pred_value < 22.0:
        return {
            'delta_temp': delta,
            'alert_level': 'cool',
            'category': 'Sejuk / Nyaman',
            'alert_class': 'alert-info',
            'icon': 'fa-snowflake',
            'recommendation': 'Suhu relatif sejuk, disarankan membawa jaket atau pakaian hangat.'
        }
    if pred_value < 28.0:
        return {
            'delta_temp': delta,
            'alert_level': 'normal',
            'category': 'Moderat / Hangat Normal',
            'alert_class': 'alert-success',
            'icon': 'fa-sun',
            'recommendation': 'Kondisi suhu ideal dan nyaman untuk aktivitas luar ruangan.'
        }
    if pred_value < 33.0:
        return {
            'delta_temp': delta,
            'alert_level': 'warning',
            'category': 'Panas / Waspada Suhu Tinggi',
            'alert_class': 'alert-warning',
            'icon': 'fa-temperature-high',
            'recommendation': 'Gunakan pelindung matahari dan cukupi asupan cairan saat beraktivitas di luar.'
        }
    return {
        'delta_temp': delta,
        'alert_level': 'danger',
        'category': 'Sangat Panas / Peringatan Gelombang Panas',
        'alert_class': 'alert-danger',
        'icon': 'fa-fire',
        'recommendation': 'Batasi aktivitas fisik berat di luar ruangan pada siang hari dan jaga hidrasi.'
    }


def prepare_feature_dict(raw_payload):
    """Validate and normalize a single JSON/dict payload into the 21 ordered model features."""
    if not isinstance(raw_payload, dict):
        raise ValueError('Payload harus berupa JSON object.')

    payload = dict(raw_payload)
    # Normalize raw CSV header variant ("Solar radiation" -> "Solar_radiation")
    if 'Solar_radiation' not in payload and 'Solar radiation' in payload:
        payload['Solar_radiation'] = payload['Solar radiation']

    station_val = payload.get('station')
    if station_val is not None and station_val != '':
        try:
            station_id = int(float(station_val))
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Nilai station tidak valid: {station_val}') from exc
        if station_id not in STATIONS:
            raise ValueError(f'Station {station_id} tidak ditemukan (valid: 1-25).')
        for geo_key in GEO_FIELDS:
            if payload.get(geo_key) in (None, ''):
                payload[geo_key] = STATIONS[station_id][geo_key]

    missing = [feat for feat in FEATURE_NAMES if feat not in payload or payload[feat] in (None, '')]
    if missing:
        raise ValueError(f'Fitur wajib belum lengkap: {", ".join(missing)}')

    cleaned = {}
    for feat in FEATURE_NAMES:
        try:
            val = float(payload[feat])
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Nilai fitur "{feat}" harus numerik, diterima: {payload[feat]!r}') from exc
        if not math.isfinite(val):
            raise ValueError(f'Nilai fitur "{feat}" tidak boleh NaN atau Infinity.')
        cleaned[feat] = val

    return cleaned


def predict_rows(feature_rows):
    """Run batch inference and build structured results for one or more validated rows."""
    df_input = pd.DataFrame(feature_rows, columns=FEATURE_NAMES)
    predictions = MODEL.predict(df_input)
    results = []
    for row_data, raw_pred in zip(feature_rows, predictions):
        pred_value = float(raw_pred)
        insight = classify_temperature(pred_value, row_data['Present_Tmax'])
        results.append({
            'prediction_Next_Tmax': round(pred_value, 2),
            'delta_temp': insight['delta_temp'],
            'alert_level': insight['alert_level'],
            'category': insight['category'],
            'recommendation': insight['recommendation'],
            'unit': 'Celsius',
            'model': 'Random Forest Regressor (100 Trees)'
        })
    return results


MODEL = load_model()
STATIONS = load_stations()
TOP_FEATURES = compute_top_features(MODEL)


@app.route('/')
def index():
    default_vals = dict(PRESET_SCENARIOS[0]['features'])
    return render_template('index.html', defaults=default_vals)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_data = {}
        for feature in FEATURE_NAMES:
            val = request.form.get(feature)
            input_data[feature] = float(val) if val is not None and val != '' else 0.0

        df_input = pd.DataFrame([input_data], columns=FEATURE_NAMES)
        pred_value = float(MODEL.predict(df_input)[0])
        insight = classify_temperature(pred_value, input_data['Present_Tmax'])

        return render_template(
            'result.html',
            inputs=input_data,
            prediction=round(pred_value, 2),
            delta=insight['delta_temp'],
            category=insight['category'],
            alert_class=insight['alert_class'],
            icon=insight['icon']
        )
    except Exception as e:
        return render_template('result.html', error=str(e))


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': MODEL is not None,
        'model_name': 'Random Forest Regressor (100 Trees)',
        'expected_features': len(FEATURE_NAMES),
        'feature_names': FEATURE_NAMES,
        'stations_loaded': len(STATIONS),
        'top_features': TOP_FEATURES
    })


@app.route('/api/stations', methods=['GET'])
def get_stations():
    return jsonify({
        'status': 'success',
        'count': len(STATIONS),
        'stations': list(STATIONS.values())
    })


@app.route('/api/presets', methods=['GET'])
def get_presets():
    return jsonify({
        'status': 'success',
        'count': len(PRESET_SCENARIOS),
        'presets': PRESET_SCENARIOS
    })


@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'status': 'error', 'message': 'Body request harus berupa JSON object.'}), 400

        cleaned = prepare_feature_dict(data)
        result = predict_rows([cleaned])[0]
        return jsonify({
            'status': 'success',
            **result,
            'top_features': TOP_FEATURES
        })
    except ValueError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Terjadi kesalahan server: {e}'}), 500


@app.route('/api/predict-batch', methods=['POST'])
def api_predict_batch():
    try:
        if 'file' in request.files:
            uploaded = request.files['file']
            if not uploaded or not uploaded.filename:
                return jsonify({'status': 'error', 'message': 'File CSV kosong.'}), 400
            df_csv = pd.read_csv(uploaded)
            if 'Solar radiation' in df_csv.columns and 'Solar_radiation' not in df_csv.columns:
                df_csv = df_csv.rename(columns={'Solar radiation': 'Solar_radiation'})
            raw_rows = df_csv.to_dict(orient='records')
        else:
            body = request.get_json(silent=True)
            if isinstance(body, dict) and isinstance(body.get('rows'), list):
                raw_rows = body['rows']
            elif isinstance(body, list):
                raw_rows = body
            else:
                return jsonify({
                    'status': 'error',
                    'message': 'Kirim JSON array, object {"rows": [...]}, atau multipart form-data "file" (.csv).'
                }), 400

        if not raw_rows:
            return jsonify({'status': 'error', 'message': 'Daftar data kosong.'}), 400
        if len(raw_rows) > 500:
            return jsonify({'status': 'error', 'message': 'Maksimal 500 baris per request batch.'}), 400

        cleaned_rows = [prepare_feature_dict(row) for row in raw_rows]
        results = predict_rows(cleaned_rows)
        temps = [item['prediction_Next_Tmax'] for item in results]

        return jsonify({
            'status': 'success',
            'count': len(results),
            'summary': {
                'avg_prediction': round(sum(temps) / len(temps), 2),
                'min_prediction': min(temps),
                'max_prediction': max(temps)
            },
            'results': results
        })
    except ValueError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Gagal memproses batch: {e}'}), 500


if __name__ == '__main__':
    host = os.environ.get('HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', 5001))
    app.run(host=host, port=port, debug=False)
