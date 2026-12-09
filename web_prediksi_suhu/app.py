from __future__ import annotations

import io
import json
import math
import os
import time
from typing import Any

import joblib
import pandas as pd
import sklearn
from flask import Flask, Response, jsonify, render_template, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Urutan 21 fitur sesuai kontrak Frontend (API_CONTRACT.md)
API_FEATURE_NAMES = [
    'Present_Tmax', 'Present_Tmin', 'LDAPS_RHmin', 'LDAPS_RHmax',
    'LDAPS_Tmax_lapse', 'LDAPS_Tmin_lapse', 'LDAPS_WS', 'LDAPS_LH',
    'LDAPS_CC1', 'LDAPS_CC2', 'LDAPS_CC3', 'LDAPS_CC4',
    'LDAPS_PPT1', 'LDAPS_PPT2', 'LDAPS_PPT3', 'LDAPS_PPT4',
    'lat', 'lon', 'DEM', 'Slope', 'Solar radiation'
]

# Urutan 21 fitur sesuai kolom training rf_seoul_model.model
MODEL_FEATURE_NAMES = [
    'Present_Tmax', 'Present_Tmin', 'LDAPS_RHmin', 'LDAPS_RHmax',
    'LDAPS_Tmax_lapse', 'LDAPS_Tmin_lapse', 'LDAPS_WS', 'LDAPS_LH',
    'LDAPS_CC1', 'LDAPS_CC2', 'LDAPS_CC3', 'LDAPS_CC4',
    'LDAPS_PPT1', 'LDAPS_PPT2', 'LDAPS_PPT3', 'LDAPS_PPT4',
    'lat', 'lon', 'DEM', 'Slope', 'Solar_radiation'
]

GEO_FIELDS = ('lat', 'lon', 'DEM', 'Slope')
MAX_BATCH_BYTES = 5 * 1024 * 1024
MAX_BATCH_ROWS = 5000

MODEL_METRICS = {
    'r2': 0.8933,
    'mae': 0.743,
    'rmse': 1.0023,
}


def resolve_model_path() -> str:
    candidates = [
        os.path.join(BASE_DIR, '..', 'model', 'rf_seoul_model.model'),
        os.path.join(BASE_DIR, 'rf_seoul_model.model'),
        'rf_seoul_model.model',
    ]
    for model_path in candidates:
        if os.path.exists(model_path):
            return model_path
    raise FileNotFoundError('Model rf_seoul_model.model tidak ditemukan.')


def load_json_file(rel_path: str) -> list[dict[str, Any]]:
    full_path = os.path.join(BASE_DIR, rel_path)
    if not os.path.exists(full_path):
        return []
    with open(full_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def compute_global_importances(model: Any) -> list[dict[str, Any]]:
    importances = getattr(model, 'feature_importances_', None)
    if importances is None:
        return []
    pairs = sorted(
        zip(API_FEATURE_NAMES, importances),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {'feature': name, 'importance': round(float(score), 4)}
        for name, score in pairs
    ]


# Load model & referensi sekali saat startup (Deserialization)
MODEL_PATH = resolve_model_path()
MODEL = joblib.load(MODEL_PATH)
STATIONS: list[dict[str, Any]] = load_json_file(os.path.join('data', 'stations.json'))
STATIONS_BY_ID: dict[int, dict[str, Any]] = {
    int(s['station_id']): s for s in STATIONS if 'station_id' in s
}
PRESETS: list[dict[str, Any]] = load_json_file(os.path.join('data', 'presets.json'))
GLOBAL_IMPORTANCES: list[dict[str, Any]] = compute_global_importances(MODEL)
TOP_FEATURES: list[dict[str, Any]] = GLOBAL_IMPORTANCES[:5]


def classify_thermal_level(temp_c: float) -> str:
    """Skala termal 5-level KMA sesuai kontrak Frontend."""
    if temp_c < 25.0:
        return 'cool'
    if temp_c < 30.0:
        return 'normal'
    if temp_c < 33.0:
        return 'warm'
    if temp_c < 35.0:
        return 'advisory'
    return 'warning'


def classify_html_alert(pred_value: float, present_tmax: float) -> dict[str, Any]:
    """Helper tampilan untuk form HTML fallback (/predict)."""
    delta = round(pred_value - present_tmax, 2)
    status = classify_thermal_level(pred_value)
    mapping = {
        'cool': ('Sejuk / Nyaman', 'alert-info', 'fa-snowflake'),
        'normal': ('Nyaman / Hangat Normal', 'alert-success', 'fa-sun'),
        'warm': ('Hangat / Waspada Suhu Tinggi', 'alert-warning', 'fa-temperature-high'),
        'advisory': ('Siaga Gelombang Panas (KMA Advisory)', 'alert-warning', 'fa-temperature-high'),
        'warning': ('Bahaya Gelombang Panas Ekstrem (KMA Warning)', 'alert-danger', 'fa-fire'),
    }
    category, alert_class, icon = mapping[status]
    return {
        'delta_temp': delta,
        'heatwave_status': status,
        'category': category,
        'alert_class': alert_class,
        'icon': icon,
    }


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> tuple[Response, int]:
    payload: dict[str, Any] = {
        'error': {
            'code': code,
            'message': message,
        }
    }
    if details is not None:
        payload['error']['details'] = details
    return jsonify(payload), status_code


def parse_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str) and value.strip() == '':
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def extract_api_feature_row(
    raw_features: dict[str, Any],
    station_id: Any = None,
) -> tuple[dict[str, float] | None, dict[str, str]]:
    """Validasi 21 fitur sesuai kontrak API (menerima 'Solar radiation' maupun 'Solar_radiation')."""
    normalized = dict(raw_features)
    if 'Solar radiation' not in normalized and 'Solar_radiation' in normalized:
        normalized['Solar radiation'] = normalized['Solar_radiation']

    if station_id is not None and station_id != '':
        try:
            sid = int(float(station_id))
            if sid in STATIONS_BY_ID:
                for geo_key in GEO_FIELDS:
                    if normalized.get(geo_key) in (None, ''):
                        normalized[geo_key] = STATIONS_BY_ID[sid][geo_key]
        except (TypeError, ValueError):
            pass

    row: dict[str, float] = {}
    field_errors: dict[str, str] = {}

    for feat in API_FEATURE_NAMES:
        if feat not in normalized:
            field_errors[feat] = f"Field '{feat}' wajib diisi."
            continue
        parsed = parse_finite_float(normalized[feat])
        if parsed is None:
            field_errors[feat] = f"Field '{feat}' harus berupa angka valid (bukan kosong atau NaN)."
            continue
        row[feat] = parsed

    if field_errors:
        return None, field_errors
    return row, {}


def to_model_dataframe(api_rows: list[dict[str, float]]) -> pd.DataFrame:
    """Konversi dict fitur API ('Solar radiation') ke DataFrame fitur model ('Solar_radiation')."""
    model_rows = []
    for row in api_rows:
        m_row = dict(row)
        m_row['Solar_radiation'] = m_row.pop('Solar radiation')
        model_rows.append(m_row)
    return pd.DataFrame(model_rows, columns=MODEL_FEATURE_NAMES)


# ==========================================
# HTML Form Routes (Fallback / Demo Modul)
# ==========================================

@app.route('/')
def index():
    default_vals = {}
    if PRESETS:
        for k, v in PRESETS[0]['features'].items():
            default_vals['Solar_radiation' if k == 'Solar radiation' else k] = v
    return render_template('index.html', defaults=default_vals)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_data = {}
        for feature in MODEL_FEATURE_NAMES:
            val = request.form.get(feature)
            input_data[feature] = float(val) if val is not None and val != '' else 0.0

        df_input = pd.DataFrame([input_data], columns=MODEL_FEATURE_NAMES)
        pred_value = float(MODEL.predict(df_input)[0])
        insight = classify_html_alert(pred_value, input_data['Present_Tmax'])

        return render_template(
            'result.html',
            inputs=input_data,
            prediction=round(pred_value, 2),
            delta=insight['delta_temp'],
            category=insight['category'],
            alert_class=insight['alert_class'],
            icon=insight['icon'],
        )
    except Exception as e:
        return render_template('result.html', error=str(e))


# ==========================================
# RESTful JSON API Routes (Sesuai API_CONTRACT.md)
# ==========================================

@app.route('/health', methods=['GET'])
@app.route('/api/health', methods=['GET'])
def api_health() -> Response:
    return jsonify({
        'status': 'ok',
        'model_loaded': MODEL is not None,
        'model_file': os.path.basename(MODEL_PATH),
        'n_features': len(API_FEATURE_NAMES),
        'sklearn_version': sklearn.__version__,
    })


@app.route('/api/model-info', methods=['GET'])
def api_model_info() -> Response:
    return jsonify({
        'algorithm': type(MODEL).__name__,
        'n_estimators': int(getattr(MODEL, 'n_estimators', 100)),
        'target': 'Next_Tmax',
        'unit': 'C',
        'metrics': MODEL_METRICS,
        'feature_names': API_FEATURE_NAMES,
        'feature_importances': GLOBAL_IMPORTANCES,
    })


@app.route('/api/stations', methods=['GET'])
def api_stations() -> Response:
    return jsonify({'stations': STATIONS})


@app.route('/api/presets', methods=['GET'])
def api_presets() -> Response:
    return jsonify({'presets': PRESETS})


@app.route('/api/predict', methods=['POST'])
def api_predict() -> tuple[Response, int] | Response:
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return error_response(
            400,
            'BAD_REQUEST',
            'Body request harus berupa JSON yang valid.',
        )

    # Mendukung format utama Frontend {"features": {...}} maupun flat JSON langsung
    if isinstance(payload.get('features'), dict):
        raw_features = payload['features']
        station_id = payload.get('station_id', payload.get('station'))
    elif any(k in payload for k in ('Present_Tmax', 'LDAPS_Tmax_lapse')):
        raw_features = payload
        station_id = payload.get('station_id', payload.get('station'))
    else:
        return error_response(
            422,
            'VALIDATION_ERROR',
            "Objek 'features' wajib disertakan berisi 21 parameter cuaca.",
            {'field_errors': {}, 'missing_columns': API_FEATURE_NAMES},
        )

    row, field_errors = extract_api_feature_row(raw_features, station_id=station_id)
    if row is None:
        return error_response(
            422,
            'VALIDATION_ERROR',
            'Input cuaca tidak valid atau belum lengkap.',
            {'field_errors': field_errors, 'missing_columns': []},
        )

    start = time.perf_counter()
    df_input = to_model_dataframe([row])
    predicted = float(MODEL.predict(df_input)[0])
    inference_ms = round((time.perf_counter() - start) * 1000.0, 2)

    predicted_rounded = round(predicted, 2)
    present_tmax = round(row['Present_Tmax'], 2)
    delta_t = round(predicted_rounded - present_tmax, 2)
    status = classify_thermal_level(predicted_rounded)

    top_factors = [
        {
            'feature': item['feature'],
            'importance': item['importance'],
            'value': round(row[item['feature']], 4),
        }
        for item in GLOBAL_IMPORTANCES[:7]
    ]

    return jsonify({
        'predicted_tmax': predicted_rounded,
        'present_tmax': present_tmax,
        'delta_t': delta_t,
        'heatwave_status': status,
        'inference_ms': inference_ms,
        'top_factors': top_factors,
    })


@app.route('/api/predict/batch', methods=['POST'])
@app.route('/api/predict-batch', methods=['POST'])
def api_predict_batch() -> tuple[Response, int] | Response:
    if 'file' not in request.files:
        return error_response(
            400,
            'BAD_REQUEST',
            "Field multipart 'file' (.csv) wajib disertakan.",
        )

    uploaded = request.files['file']
    filename = (uploaded.filename or '').lower()
    if not filename.endswith('.csv'):
        return error_response(
            400,
            'INVALID_CSV',
            'Berkas unggahan harus berekstensi .csv.',
        )

    raw_bytes = uploaded.read()
    if len(raw_bytes) > MAX_BATCH_BYTES:
        return error_response(
            413,
            'PAYLOAD_TOO_LARGE',
            'Ukuran file CSV melebihi batas maksimal 5 MB.',
        )

    if not raw_bytes.strip():
        return error_response(
            400,
            'INVALID_CSV',
            'File CSV kosong.',
        )

    try:
        csv_text = raw_bytes.decode('utf-8-sig')
        df_csv = pd.read_csv(io.StringIO(csv_text))
    except Exception as exc:
        return error_response(
            400,
            'INVALID_CSV',
            f'Gagal membaca struktur file CSV: {exc}',
        )

    if len(df_csv) == 0:
        return error_response(
            400,
            'INVALID_CSV',
            'File CSV tidak memiliki baris data.',
        )

    if len(df_csv) > MAX_BATCH_ROWS:
        return error_response(
            413,
            'PAYLOAD_TOO_LARGE',
            f'Jumlah baris melebihi batas maksimal {MAX_BATCH_ROWS} baris.',
        )

    if 'Solar radiation' not in df_csv.columns and 'Solar_radiation' in df_csv.columns:
        df_csv = df_csv.rename(columns={'Solar_radiation': 'Solar radiation'})

    missing_columns = [col for col in API_FEATURE_NAMES if col not in df_csv.columns]
    if missing_columns:
        return error_response(
            400,
            'INVALID_CSV',
            'Kolom wajib pada CSV belum lengkap.',
            {'missing_columns': missing_columns},
        )

    valid_rows: list[dict[str, float]] = []
    valid_indices: list[int] = []
    row_results: list[dict[str, Any]] = []

    has_date = 'Date' in df_csv.columns
    has_station = 'station' in df_csv.columns

    for idx, series in df_csv.iterrows():
        row_num = int(idx) + 1
        label_parts: list[str] = []
        if has_date and pd.notna(series['Date']):
            label_parts.append(str(series['Date']).strip())
        if has_station and pd.notna(series['station']):
            try:
                label_parts.append(f"Stasiun {int(float(series['station']))}")
            except (TypeError, ValueError):
                label_parts.append(str(series['station']).strip())
        row_label = ' | '.join(label_parts) if label_parts else f'Baris {row_num}'

        parsed_row: dict[str, float] = {}
        invalid_cols: list[str] = []
        for feat in API_FEATURE_NAMES:
            val = parse_finite_float(series[feat])
            if val is None:
                invalid_cols.append(feat)
            else:
                parsed_row[feat] = val

        if invalid_cols:
            preview_cols = ', '.join(invalid_cols[:3])
            extra = f' (+{len(invalid_cols) - 3} lainnya)' if len(invalid_cols) > 3 else ''
            row_results.append({
                'row_index': row_num,
                'row_label': row_label,
                'present_tmax': parse_finite_float(series.get('Present_Tmax')),
                'predicted_tmax': None,
                'delta_t': None,
                'heatwave_status': None,
                'error': f'Nilai tidak valid pada: {preview_cols}{extra}',
            })
        else:
            valid_indices.append(len(row_results))
            valid_rows.append(parsed_row)
            row_results.append({
                'row_index': row_num,
                'row_label': row_label,
                'present_tmax': round(parsed_row['Present_Tmax'], 2),
                'predicted_tmax': None,
                'delta_t': None,
                'heatwave_status': None,
                'error': None,
            })

    start = time.perf_counter()
    predicted_values: list[float] = []
    if valid_rows:
        df_batch = to_model_dataframe(valid_rows)
        preds = MODEL.predict(df_batch)
        for result_pos, pred in zip(valid_indices, preds):
            pred_rounded = round(float(pred), 2)
            present = row_results[result_pos]['present_tmax']
            status = classify_thermal_level(pred_rounded)
            row_results[result_pos]['predicted_tmax'] = pred_rounded
            row_results[result_pos]['delta_t'] = round(pred_rounded - present, 2)
            row_results[result_pos]['heatwave_status'] = status
            predicted_values.append(pred_rounded)
    inference_ms = round((time.perf_counter() - start) * 1000.0, 2)

    advisory_count = sum(1 for item in row_results if item['heatwave_status'] == 'advisory')
    warning_count = sum(1 for item in row_results if item['heatwave_status'] == 'warning')

    summary = {
        'min_tmax': round(min(predicted_values), 2) if predicted_values else None,
        'max_tmax': round(max(predicted_values), 2) if predicted_values else None,
        'avg_tmax': round(sum(predicted_values) / len(predicted_values), 2) if predicted_values else None,
        'advisory_count': advisory_count,
        'warning_count': warning_count,
    }

    return jsonify({
        'total_rows': len(df_csv),
        'processed_rows': len(valid_rows),
        'failed_rows': len(df_csv) - len(valid_rows),
        'inference_ms': inference_ms,
        'summary': summary,
        'rows': row_results,
    })


if __name__ == '__main__':
    host = os.environ.get('HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', 5001))
    app.run(host=host, port=port, debug=False)
