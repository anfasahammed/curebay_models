"""
CureBay — Chief Complaint UX Engine
------------------------------------
Drives the progressive-disclosure flow:
    Home grid (8 icons)  ->  symptom chips  ->  red-flag Y/N  ->
    demographics  ->  vitals  ->  build feature vector  ->  ML model

Plus:
- Voice keyword routing (Indic colloquial -> chief complaint)
- Red-flag override post-processing (force triage levels for safety)
- Builds the 85-feature vector in EXACT order the ONNX model expects

This is the "brains" between the UI taps and the model input.

Run:
    python complaint_engine.py        # demo with a sample flow
"""

import json
from pathlib import Path
import numpy as np
import yaml

HERE = Path.cwd()
CHIEF_PATH    = HERE / "chief_complaints.yaml"
SCHEMA_PATH   = HERE / "feature_schema.json"
ENCODERS_PATH = HERE / "models" / "label_encoders.json"

# =========================================================================
# 1. LOADERS
# =========================================================================
def load_complaints():
    with open(CHIEF_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_schema():
    with open(SCHEMA_PATH) as f:
        return json.load(f)

def load_encoders():
    with open(ENCODERS_PATH) as f:
        return json.load(f)

# =========================================================================
# 2. UX FLOW HELPERS
# =========================================================================
def list_complaints(complaints_yaml, lang="en"):
    """Return the home-grid items (icon + label) for stage 1."""
    out = []
    for key, c in complaints_yaml["complaints"].items():
        label = (c.get("label_translations", {}).get(lang)
                 if lang != "en" else c["label"])
        out.append({"key": key, "icon": c["icon"], "label": label})
    return out

def get_chips(complaints_yaml, complaint_key):
    """Return the chips to show in stage 2 for a chosen complaint."""
    return complaints_yaml["complaints"][complaint_key]["primary_chips"]

def get_red_flags(complaints_yaml, complaint_key):
    """Return the Y/N safety questions for stage 3."""
    return complaints_yaml["complaints"][complaint_key]["red_flags"]

def voice_to_complaint(transcribed_text, complaints_yaml):
    """
    Map free-text voice transcription -> a complaint key.
    Looks for any voice_keyword as a substring (case-insensitive).
    Returns the matching complaint key, or None if no match.
    """
    text = transcribed_text.lower()
    best_match = None
    best_hits = 0
    for key, c in complaints_yaml["complaints"].items():
        hits = sum(1 for kw in c.get("voice_keywords", []) if kw.lower() in text)
        if hits > best_hits:
            best_hits = hits
            best_match = key
    return best_match

# =========================================================================
# 3. FEATURE-VECTOR BUILDER
# This is the critical bridge: UI selections -> 85-float array for ONNX
# =========================================================================
NORMAL_DEFAULTS = {  # used when worker skips a vital
    "temp_c":         37.0,
    "pulse_bpm":      80,
    "sbp_mmhg":       120,
    "dbp_mmhg":       80,
    "spo2_pct":       98,
    "resp_rate":      16,
    "hb_gdl":         13.0,
    "hba1c_pct":      5.4,
    "random_glucose": 100,
}

def build_feature_vector(patient_input, schema):
    """
    patient_input: dict from the UI containing
        age, sex ("M"/"F"), has_diabetes, has_hypertension, is_smoker,
        vitals (subset of NORMAL_DEFAULTS keys),
        symptoms_marked (list of canonical symptom ids — from chips + red flags)
    schema: feature_schema.json contents

    Returns: np.float32 array shape (1, 85) in the exact order the model expects.
    """
    feature_order = (schema["demographic_features"]
                     + schema["vital_features"]
                     + schema["symptom_features"])

    vec = []
    for feat in feature_order:
        if feat == "age":
            vec.append(float(patient_input.get("age", 30)))
        elif feat == "sex":
            vec.append(1.0 if patient_input.get("sex","F") == "F" else 0.0)
        elif feat in ("has_diabetes","has_hypertension","is_smoker"):
            vec.append(float(patient_input.get(feat, 0)))
        elif feat in NORMAL_DEFAULTS:
            v = patient_input.get("vitals", {}).get(feat, NORMAL_DEFAULTS[feat])
            vec.append(float(v))
        elif feat.startswith("sym_"):
            symptom_id = feat[4:]   # strip "sym_"
            vec.append(1.0 if symptom_id in patient_input.get("symptoms_marked", [])
                       else 0.0)
        else:
            vec.append(0.0)

    return np.array(vec, dtype=np.float32).reshape(1, -1)

# =========================================================================
# 4. RED-FLAG TRIAGE OVERRIDE
# Safety net: even if model says "normal", a red flag forces escalation
# =========================================================================
TRIAGE_RANK = {"normal": 0, "urgent": 1, "emergency": 2}

def apply_red_flag_override(model_triage, marked_red_flags, complaints_yaml):
    """Bump triage up if any marked symptom is in the override lists."""
    overrides = complaints_yaml.get("red_flag_overrides", {})
    force_emergency = set(overrides.get("force_emergency", []))
    force_urgent    = set(overrides.get("force_urgent_minimum", []))

    final = model_triage
    if force_emergency & set(marked_red_flags):
        final = "emergency"
    elif force_urgent & set(marked_red_flags):
        if TRIAGE_RANK[model_triage] < TRIAGE_RANK["urgent"]:
            final = "urgent"
    return final

# =========================================================================
# 5. END-TO-END DEMO
# =========================================================================
def demo():
    print("="*68)
    print("CureBay UX Engine — Demo Flow")
    print("="*68)

    complaints = load_complaints()
    schema     = load_schema()

    # --- STAGE 1: Home grid -------------------------------------------------
    print("\n[Stage 1] Home grid (English):")
    for item in list_complaints(complaints, lang="en"):
        print(f"   {item['icon']}  {item['label']:30s}  ({item['key']})")

    print("\n[Stage 1] Same grid in Hindi:")
    for item in list_complaints(complaints, lang="hi"):
        print(f"   {item['icon']}  {item['label']:30s}  ({item['key']})")

    # --- VOICE INPUT --------------------------------------------------------
    print("\n[Voice routing examples]")
    samples = [
        "Patient ko teen din se bukhar aur thand lag rahi hai",       # Hindi: fever + chills
        "Bachche ko loose motion ho raha hai",                          # Hindi: child diarrhea
        "Saanp ne kata hai, sujan aa gayi",                             # Hindi: snake bite
        "Chest me dard ho raha hai aur thanda paseena",                # Hindi: chest pain
    ]
    for s in samples:
        print(f"   '{s}'")
        print(f"     -> {voice_to_complaint(s, complaints)}")

    # --- SIMULATE A FULL FLOW ----------------------------------------------
    print("\n" + "-"*68)
    print("[Stage 2-7] Simulated flow: Worker picks 'fever' for a 6-year-old")
    print("-"*68)

    chosen = "fever"
    chips     = get_chips(complaints, chosen)
    red_flags = get_red_flags(complaints, chosen)

    print(f"\nChips shown for '{chosen}' ({len(chips)} chips):")
    for c in chips:
        print(f"   [ ] {c['label']}  ({c['id']})")

    # Worker taps these chips
    chips_marked = ["high_fever", "chills", "vomiting", "headache"]
    print(f"\nWorker tapped: {chips_marked}")

    print(f"\nRed-flag questions ({len(red_flags)}):")
    for rf in red_flags:
        print(f"   {rf['label']}")
    flags_marked = ["altered_consciousness"]   # worker says YES to this one
    print(f"\nWorker said YES to: {flags_marked}")

    all_symptoms = chips_marked + flags_marked

    # --- DEMOGRAPHICS + VITALS ---------------------------------------------
    patient = {
        "age": 6, "sex": "M",
        "has_diabetes": 0, "has_hypertension": 0, "is_smoker": 0,
        "vitals": {
            "temp_c":   40.2,
            "pulse_bpm":135,
            "spo2_pct": 92,
            "resp_rate":38,
            # other vitals defaulted
        },
        "symptoms_marked": all_symptoms,
    }
    print(f"\nPatient: age={patient['age']}  sex={patient['sex']}")
    print(f"Vitals: {patient['vitals']}")

    # --- BUILD FEATURE VECTOR ----------------------------------------------
    X = build_feature_vector(patient, schema)
    print(f"\nFeature vector shape: {X.shape}  dtype: {X.dtype}")
    print(f"(85 features, ready to feed onnxruntime InferenceSession)")

    # --- SIMULATE MODEL OUTPUT (model would predict here) ------------------
    # Pretend the model said: "viral_fever_uri" / "urgent"
    fake_model_disease = "viral_fever_uri"
    fake_model_triage  = "urgent"
    print(f"\nMock model output:  disease='{fake_model_disease}'  triage='{fake_model_triage}'")

    # --- APPLY RED-FLAG OVERRIDE (the safety net) --------------------------
    final_triage = apply_red_flag_override(fake_model_triage,
                                           all_symptoms, complaints)
    print(f"After red-flag override: triage='{final_triage}'")
    print("(altered_consciousness -> forced to EMERGENCY, overriding model)")

    # --- HAND OFF TO GUIDANCE LOADER ---------------------------------------
    print(f"\nNext step: render_for_screen('{fake_model_disease}', '{final_triage}')")
    print(f"           from guidance_loader.py to show the DO/DON'T card.")

    print("\n" + "="*68)
    print("Flow complete. Worker's total taps: ~12. Total time: ~75s.")
    print("="*68)


if __name__ == "__main__":
    demo()
