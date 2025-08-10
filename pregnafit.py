"""
pregnafit_full.py

Full PregnaFit backend:
 - trains a RiskLevel model from maternal health CSV
 - predicts risk for a new user
 - computes condition from weight change
 - returns a month-wise, meal-by-meal diet plan from the diet CSV
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import sys

# ---------- Config (change filenames if needed) ----------
MATERNAL_CSV = "maternal_health_risk.csv"   # your maternal dataset
DIET_CSV = "south_indian_pregnancy_diet_chart_updated.csv"  # your diet dataset
MODEL_FILE = "pregnafit_model.joblib"
LE_FILE = "pregnafit_label_encoder.joblib"

# ---------- Helper: load CSV with safe message ----------
def safe_read_csv(path):
    try:
        df = pd.read_csv(path)
        print(f"Loaded '{path}' (rows={len(df)}, cols={len(df.columns)})")
        return df
    except FileNotFoundError:
        print(f"ERROR: File not found: {path}")
        sys.exit(1)

# ---------- 1) TRAIN / LOAD MODEL ----------
def train_and_save_model(maternal_df):
    # Heuristic: find the target column (Risk-like)
    target_candidates = [c for c in maternal_df.columns if "risk" in c.lower() or "risklevel" in c.lower() or "risk level" in c.lower()]
    if target_candidates:
        target_col = target_candidates[0]
    else:
        # fallback to last column
        target_col = maternal_df.columns[-1]
    print(f"Using target column for ML: '{target_col}'")

    # Select numeric features
    X = maternal_df.drop(columns=[target_col])
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) == 0:
        # try coercion
        X = X.apply(pd.to_numeric, errors="coerce")
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) == 0:
        print("ERROR: No numeric features found in maternal dataset for training.")
        sys.exit(1)

    X_numeric = X[numeric_cols].copy()
    y = maternal_df[target_col].astype(str).copy()

    # Label encode target
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Build pipeline
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X_numeric, y_enc, test_size=0.2, random_state=42, stratify=y_enc if len(np.unique(y_enc))>1 else None)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred) if len(y_test)>0 else 0.0
    print(f"Trained model accuracy on test split: {acc:.3f}")

    # Save model and label encoder and feature order
    joblib.dump({"pipeline": pipeline, "feature_cols": numeric_cols}, MODEL_FILE)
    joblib.dump(le, LE_FILE)
    print(f"Saved model -> {MODEL_FILE}, label encoder -> {LE_FILE}")
    return numeric_cols, le

def load_model():
    obj = joblib.load(MODEL_FILE)
    pipeline = obj["pipeline"]
    feature_cols = obj["feature_cols"]
    le = joblib.load(LE_FILE)
    return pipeline, feature_cols, le

# ---------- 2) DIET CSV: detect columns ----------
def detect_diet_columns(diet_df):
    cols = [c.strip() for c in diet_df.columns.tolist()]
    # possible names
    cond_col = next((c for c in cols if any(k in c.lower() for k in ("nutritional", "condition", "status", "nutrition"))), None)
    month_col = next((c for c in cols if "month" in c.lower() or "preg" in c.lower()), None)
    mealtime_col = next((c for c in cols if any(k in c.lower() for k in ("meal_time", "meal time", "meal", "meal_time", "mealtime"))), None)
    fooditem_col = next((c for c in cols if any(k in c.lower() for k in ("food_item", "food item", "food", "food_item"))), None)
    portion_col = next((c for c in cols if "portion" in c.lower()), None)
    notes_col = next((c for c in cols if "note" in c.lower()), None)
    calories_col = next((c for c in cols if "calor" in c.lower()), None)
    # risk-like column (if present)
    risk_col = next((c for c in cols if "risk" in c.lower() or "level" in c.lower()), None)

    mapping = {
        "condition": cond_col,
        "month": month_col,
        "meal_time": mealtime_col,
        "food_item": fooditem_col,
        "portion": portion_col,
        "notes": notes_col,
        "calories": calories_col,
        "risk": risk_col
    }
    print("Detected diet CSV columns mapping:", mapping)
    return mapping

# ---------- 3) Determine maternal condition ----------
def determine_condition(weight_before, weight_after, month=None):
    gain = weight_after - weight_before
    # reasonable pregnancy gain ranges depend on BMI; simplified heuristics:
    if gain < 6:
        condition = "Undernourished"
    elif gain > 15:
        condition = "Overweight"
    else:
        condition = "Normal"
    return condition, gain

# ---------- 4) Get diet plan (month-wise) ----------
def get_monthly_meal_plan(diet_df, mapping, month, condition, risk_label):
    df = diet_df.copy()
    cond_col = mapping["condition"]
    month_col = mapping["month"]
    meal_col = mapping["meal_time"] or mapping["food_item"]  # fallback
    food_col = mapping["food_item"] or meal_col
    portion_col = mapping["portion"]
    notes_col = mapping["notes"]
    calories_col = mapping["calories"]
    risk_col = mapping["risk"]

    # Normalize strings if present
    if cond_col:
        df['_cond_norm'] = df[cond_col].astype(str).str.strip().str.lower()
    else:
        df['_cond_norm'] = ""

    if risk_col:
        df['_risk_norm'] = df[risk_col].astype(str).str.strip().str.lower()
    else:
        df['_risk_norm'] = ""

    # Normalize month if exists
    if month_col:
        # try to extract numeric month where possible
        df['_month_num'] = pd.to_numeric(df[month_col].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    else:
        df['_month_num'] = np.nan

    # filter by condition and risk if available
    cond_filter = df['_cond_norm'] == condition.lower()
    risk_filter = True
    if risk_col:
        risk_filter = df['_risk_norm'] == risk_label.lower()

    month_filter = True
    if not np.isnan(month) and month_col:
        month_filter = df['_month_num'] == int(month)

    filtered = df[cond_filter & risk_filter & month_filter]

    # If nothing found, relax month filter
    if filtered.empty and cond_col:
        filtered = df[cond_filter & risk_filter]

    # If still empty, relax risk filter
    if filtered.empty and cond_col:
        filtered = df[cond_filter]

    # If still empty, give top rows as fallback
    if filtered.empty:
        filtered = df.head(8)

    # Return grouped by meal time (to print breakfast/lunch/dinner/snacks)
    if meal_col:
        grouped = {}
        for _, row in filtered.iterrows():
            meal_time = str(row[meal_col]) if pd.notna(row[meal_col]) else "Meal"
            item = str(row[food_col]) if pd.notna(row[food_col]) else ""
            portion = str(row[portion_col]) if portion_col and pd.notna(row.get(portion_col, np.nan)) else ""
            notes = str(row[notes_col]) if notes_col and pd.notna(row.get(notes_col, np.nan)) else ""
            calories = str(row[calories_col]) if calories_col and pd.notna(row.get(calories_col, np.nan)) else ""
            entry = {"item": item, "portion": portion, "calories": calories, "notes": notes}
            grouped.setdefault(meal_time, []).append(entry)
        return grouped
    else:
        # if no meal column, return a simple list
        items = []
        for _, row in filtered.iterrows():
            item = str(row[food_col]) if pd.notna(row[food_col]) else ""
            items.append({"item": item})
        return {"Meals": items}

# ---------- MAIN ----------
def main():
    # Load files
    maternal_df = safe_read_csv(MATERNAL_CSV)
    diet_df = safe_read_csv(DIET_CSV)

    # Train model (or load if model file exists)
    try:
        pipeline_obj = joblib.load(MODEL_FILE)
        pipeline = pipeline_obj["pipeline"]
        feature_cols = pipeline_obj["feature_cols"]
        le = joblib.load(LE_FILE)
        print("Loaded existing model.")
    except Exception:
        print("Training model (this may take a moment)...")
        feature_cols, le = train_and_save_model(maternal_df)
        pipeline, feature_cols, le = load_model()

    # Detect diet columns
    mapping = detect_diet_columns(diet_df)

    # Ask user input
    print("\n=== PregnaFit — Enter patient details ===")
    try:
        age = float(input("Age (years): ").strip())
    except:
        age = np.nan
    try:
        height_cm = float(input("Height (cm) [optional - press enter to skip]: ") or np.nan)
    except:
        height_cm = np.nan
    try:
        weight_before = float(input("Pre-pregnancy weight (kg): ").strip())
        weight_now = float(input("Current weight (kg): ").strip())
    except:
        print("Please enter valid numeric weights.")
        return
    try:
        month = int(input("Current pregnancy month (1-9) [enter 0 to skip]: ") or 0)
        if month == 0:
            month = np.nan
    except:
        month = np.nan

    # Collect numeric features for model in correct order
    # If expected feature columns exist in maternal_df, ask user for those values.
    pipeline_obj = joblib.load(MODEL_FILE)
    feature_cols = pipeline_obj["feature_cols"]
    user_features = []
    print("\nEnter readings required for prediction (press Enter to use NaN):")
    for col in feature_cols:
        # Ask user for each feature (if it's Age or already provided, reuse)
        if col.lower() in ("age",) and not np.isnan(age):
            user_val = age
        elif col.lower() in ("weight", "preweight", "pre_preg_weight") and not np.isnan(weight_before):
            user_val = weight_before
        else:
            raw = input(f" {col}: ").strip()
            user_val = float(raw) if raw != "" else np.nan
        user_features.append(user_val)

    # Build dataframe in same column order
    X_input = pd.DataFrame([user_features], columns=feature_cols)

    # Predict risk
    pipeline_obj = joblib.load(MODEL_FILE)
    pipeline = pipeline_obj["pipeline"]
    pred_enc = pipeline.predict(X_input)[0]
    le = joblib.load(LE_FILE)
    pred_label = le.inverse_transform([pred_enc])[0]
    print(f"\nPredicted Health Risk: {pred_label}")

    # Determine condition
    condition, gain = determine_condition(weight_before, weight_now, month)
    print(f"Determined maternal condition from weight gain ({gain:.1f} kg): {condition}")

    # Lookup diet plan
    grouped_plan = get_monthly_meal_plan(diet_df, mapping, month, condition, pred_label)

    # Pretty print the meal plan
    print("\n=== Recommended Day Plan ===")
    for meal_time, entries in grouped_plan.items():
        print(f"\n-- {meal_time} --")
        for e in entries:
            line = e.get("item", "")
            if e.get("portion"):
                line += f" | Portion: {e['portion']}"
            if e.get("calories"):
                line += f" | Calories: {e['calories']}"
            if e.get("notes"):
                line += f" | Notes: {e['notes']}"
            print(" •", line)

    print("\n(Advice: this is a diet suggestion. For medical concerns, consult a clinician.)")

if __name__ == "__main__":
    main()
