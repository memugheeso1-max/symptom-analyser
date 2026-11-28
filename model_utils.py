"""
model_utils.py
--------------
Handles loading the existing trained `.pkl` model once via joblib, inspecting its
feature schema, converting extracted symptom names into the exact DataFrame
format expected by the model, and running prediction + confidence scoring.
"""

from pathlib import Path
import re
import warnings
import joblib
import pandas as pd
import streamlit as st

MODEL_FILENAME = "symptom_model.pkl"

# Used only if a loaded model does not carry `feature_names_in_`.
FALLBACK_FEATURES = [
    "fever",
    "cough",
    "headache",
    "fatigue",
    "sore_throat",
]


def find_model_path():
    """Return (resolved_path_or_none, expected_default_path) for symptom_model.pkl."""
    app_dir = Path(__file__).resolve().parent
    primary_path = app_dir / MODEL_FILENAME
    if primary_path.is_file():
        return primary_path, primary_path

    parent_path = app_dir.parent / MODEL_FILENAME
    if parent_path.is_file():
        return parent_path, primary_path

    return None, primary_path


@st.cache_resource(show_spinner=False)
def load_trained_model(model_path_str):
    """
    Load the pre-trained model once and cache it across Streamlit reruns.
    Never retrains or modifies the model.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(model_path_str)


def format_label(raw_name):
    """Turn raw column/class names like ' skin_rash' or 'regurgitation.1' into clean text."""
    cleaned = raw_name.strip()
    if cleaned.endswith(".1"):
        cleaned = cleaned[:-2]
    cleaned = cleaned.replace("_", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.title()


def format_class_name(raw_class):
    """Clean extra whitespace from model class labels while preserving casing."""
    return re.sub(r"\s+", " ", str(raw_class).strip())


def inspect_model_schema(model):
    """
    Inspect the loaded model to determine its type, expected features,
    input encoding mode, target classes, and probability support.
    """
    model_type = type(model).__name__
    n_features = getattr(model, "n_features_in_", None)
    classes = [str(c) for c in model.classes_] if hasattr(model, "classes_") else []
    supports_proba = callable(getattr(model, "predict_proba", None))

    if hasattr(model, "feature_names_in_"):
        feature_names = [str(col) for col in model.feature_names_in_]
        feature_source = "model.feature_names_in_"
    else:
        feature_names = list(FALLBACK_FEATURES)
        feature_source = "FALLBACK_FEATURES"

    slot_pattern = re.compile(r"^Symptom_(\d+)_(.+)$")
    slot_matches = [slot_pattern.match(name) for name in feature_names]

    if feature_names and all(match is not None for match in slot_matches):
        symptom_slots = {}
        max_slot = 0
        for match, exact_col in zip(slot_matches, feature_names):
            slot_num = int(match.group(1))
            clean_key = match.group(2).strip()
            max_slot = max(max_slot, slot_num)
            symptom_slots.setdefault(clean_key, {})[slot_num] = exact_col

        symptom_keys = sorted(symptom_slots.keys())
        mode = "slot_dummies"
    else:
        symptom_slots = {}
        max_slot = len(feature_names)
        symptom_keys = list(feature_names)
        mode = "binary"

    display_map = {key: format_label(key) for key in symptom_keys}

    return {
        "model_type": model_type,
        "n_features": n_features,
        "feature_names": feature_names,
        "feature_source": feature_source,
        "mode": mode,
        "symptom_keys": symptom_keys,
        "display_map": display_map,
        "symptom_slots": symptom_slots,
        "max_slot": max_slot,
        "classes": classes,
        "supports_proba": supports_proba,
    }


def _assign_symptoms_to_slots(selected_keys, symptom_slots, max_slot):
    """
    Match each extracted symptom to a unique Symptom_<N> column that exists in the
    model's one-hot encoded training matrix (preserving exact column names).
    """
    ordered = sorted(
        selected_keys,
        key=lambda k: (len(symptom_slots.get(k, {})), min(symptom_slots.get(k, {999: ""}).keys())),
    )
    used_slots = set()
    assigned_cols = []

    def backtrack(idx):
        if idx == len(ordered):
            return True
        sym = ordered[idx]
        for slot_num in sorted(symptom_slots.get(sym, {}).keys()):
            if slot_num <= max_slot and slot_num not in used_slots:
                used_slots.add(slot_num)
                assigned_cols.append(symptom_slots[sym][slot_num])
                if backtrack(idx + 1):
                    return True
                assigned_cols.pop()
                used_slots.remove(slot_num)
        return False

    if backtrack(0):
        return assigned_cols

    # Fallback if more symptoms or conflicting positions occur
    fallback_cols = []
    for sym in ordered:
        slots = sorted(symptom_slots.get(sym, {}).keys())
        if slots:
            fallback_cols.append(symptom_slots[sym][slots[0]])
    return fallback_cols


def build_feature_dataframe(extracted_symptoms, schema):
    """
    Convert a list of standardized symptom keys into a 1-row pandas DataFrame
    matching the exact columns and order expected by the trained model.
    """
    feature_names = schema["feature_names"]
    valid_set = set(schema["symptom_keys"])
    filtered = [s for s in extracted_symptoms if s in valid_set]

    if schema["mode"] == "slot_dummies":
        capped = filtered[: schema["max_slot"]]
        active_cols = set(
            _assign_symptoms_to_slots(capped, schema["symptom_slots"], schema["max_slot"])
        )
        row_values = [1 if col in active_cols else 0 for col in feature_names]
    else:
        selected_set = set(filtered)
        row_values = [1 if col in selected_set else 0 for col in feature_names]

    return pd.DataFrame([row_values], columns=feature_names)


def predict_from_symptoms(model, schema, extracted_symptoms, top_k=3):
    """
    Run model.predict() and model.predict_proba() (when supported) on the
    extracted symptoms and return structured results.
    """
    input_df = build_feature_dataframe(extracted_symptoms, schema)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw_pred = model.predict(input_df)[0]

        ranked_results = []
        if schema["supports_proba"]:
            probs = model.predict_proba(input_df)[0]
            pairs = [
                (format_class_name(cls), round(float(prob) * 100.0, 1))
                for cls, prob in zip(model.classes_, probs)
            ]
            pairs.sort(key=lambda item: item[1], reverse=True)
            ranked_results = pairs[:top_k]
        else:
            ranked_results = [(format_class_name(raw_pred), None)]

    top_label = ranked_results[0][0] if ranked_results else format_class_name(raw_pred)
    top_confidence = ranked_results[0][1] if ranked_results else None

    return {
        "top_prediction": top_label,
        "top_confidence": top_confidence,
        "ranked_results": ranked_results,
        "supports_proba": schema["supports_proba"],
        "input_feature_count": input_df.shape[1],
    }
