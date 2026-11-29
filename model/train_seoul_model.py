import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import os

def train_and_save():
    url = 'https://raw.githubusercontent.com/matthewpriantara/Data_Mining_Practice/main/uts/Bias_correction_ucl.csv'
    print(f"Mengunduh dataset dari {url}...")
    df = pd.read_csv(url)
    print(f"Dimensi data awal: {df.shape}")
    
    # Standarisasi nama kolom tanpa spasi
    df.columns = [c.strip().replace(' ', '_') for c in df.columns]
    
    df_clean = df.dropna().copy()
    print(f"Dimensi data setelah dropna: {df_clean.shape}")
    
    fitur_drop = ['station', 'Date', 'Next_Tmax', 'Next_Tmin']
    X = df_clean.drop(columns=fitur_drop)
    y = df_clean['Next_Tmax']
    
    print(f"Fitur pelatihan ({len(X.columns)} fitur): {list(X.columns)}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("Melatih model Random Forest Regressor (100 estimators)...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    
    preds = rf_model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    
    print(f"\nEvaluasi Model pada Data Testing:")
    print(f"R-squared (R2) Score : {r2:.4f}")
    print(f"Mean Absolute Error  : {mae:.4f} Celsius")
    print(f"Root Mean Sq Error   : {rmse:.4f} Celsius")
    
    # Simpan model
    model_filename = 'rf_seoul_model.model'
    joblib.dump(rf_model, model_filename)
    
    target_dir = os.path.join(os.path.dirname(__file__), 'app_seoul_temp')
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, model_filename)
    joblib.dump(rf_model, target_path)
    
    print(f"Model tersimpan di: {model_filename} dan {target_path}")

if __name__ == '__main__':
    train_and_save()
