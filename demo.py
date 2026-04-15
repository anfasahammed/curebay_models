"""
CureBay AIC 2026 — End-to-End Demo
====================================
Runs a complete patient through the full pipeline, EXACTLY as the
Android app would:

    INPUT:  Hindi voice text + (optional) skin photo + chips + vitals
              ↓
    1. Symptom extraction (Hindi colloquial → canonical IDs)
    2. Chief complaint routing (auto-pick icon from text)
    3. Skin image classification (TFLite, optional)
    4. Build 85-feature vector
    5. XGBoost disease + triage (ONNX inference)
    6. Red-flag override (safety net)
    7. Treatment guidance lookup
              ↓
    OUTPUT: Color-coded triage card with DO / DO NOT / REFER

Use:
    python demo.py                          # interactive — type input
    python demo.py --case 1                 # run pre-built test case 1
    python demo.py --case all               # run all 5 test cases

Setup:
    pip install onnxruntime tensorflow pyyaml numpy pandas
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).parent if "__file__" in dir() else Path.cwd()

# Paths to all the artifacts
DICT_PATH       = HERE / "symptom_dictionary.yaml"
COMPLAINTS_PATH = HERE / "chief_complaints.yaml"
GUIDANCE_PATH   = HERE / "treatment_guidance.yaml"
SCHEMA_PATH     = HERE / "feature_schema.json"
MODELS_DIR      = HERE / "models"
DISEASE_ONNX    = MODELS_DIR / "disease_model.onnx"
TRIAGE_ONNX     = MODELS_DIR / "triage_model.onnx"
ENCODERS_JSON   = MODELS_DIR / "label_encoders.json"
SKIN_TFLITE     = MODELS_DIR / "skin_classifier.tflite"
SKIN_LABELS     = MODELS_DIR / "skin_classifier_labels.json"

# Reuse the engines we already built
sys.path.insert(0, str(HERE))
from symptom_extractor import (
    extract_symptoms, route_to_complaint, auto_tick_chips,
    load_dictionary, load_complaints,
)
from complaint_engine import build_feature_vector, apply_red_flag_override
from guidance_loader import load_guidance, render_for_screen, pretty_print


# =========================================================================
# 1. MODEL LOADERS
# =========================================================================
class TriageEngine:
    """Wraps the two ONNX models + label encoder."""

    def __init__(self):
        try:
            import onnxruntime as ort
        except ImportError:
            print("ERROR: install onnxruntime:  pip install onnxruntime")
            sys.exit(1)

        if not DISEASE_ONNX.exists() or not TRIAGE_ONNX.exists():
            print(f"ERROR: ONNX models not found in {MODELS_DIR}/")
            print(f"       Run train_models.py and export_onnx.py first.")
            sys.exit(1)

        self.disease_sess = ort.InferenceSession(
            str(DISEASE_ONNX), providers=["CPUExecutionProvider"])
        self.triage_sess  = ort.InferenceSession(
            str(TRIAGE_ONNX),  providers=["CPUExecutionProvider"])

        with open(ENCODERS_JSON) as f:
            enc = json.load(f)
        self.disease_classes = enc["disease_classes"]
        self.triage_classes  = enc["triage_classes"]
        self.feature_order   = enc["feature_order"]

    def predict(self, X):
        """X: numpy array shape (1, 85). Returns dict with top3 + triage."""
        X = X.astype(np.float32)

        # Disease — ONNX outputs [labels, probabilities]
        d_out = self.disease_sess.run(None, {"input": X})
        d_label = int(d_out[0][0])
        d_probs_raw = d_out[1][0]
        # ONNX may return list of dicts or array — normalize
        if isinstance(d_probs_raw, dict):
            d_probs = np.array([d_probs_raw[i] for i in range(len(self.disease_classes))])
        else:
            d_probs = np.array(d_probs_raw, dtype=np.float32)
        top3_idx = d_probs.argsort()[-3:][::-1]
        top3 = [{
            "disease":     self.disease_classes[i],
            "probability": float(d_probs[i]),
        } for i in top3_idx]

        # Triage
        t_out = self.triage_sess.run(None, {"input": X})
        t_label = int(t_out[0][0])
        triage  = self.triage_classes[t_label]

        return {"top3_diseases": top3, "triage": triage}


class SkinClassifier:
    """Wraps the TFLite skin/lesion classifier (optional)."""

    def __init__(self):
        if not SKIN_TFLITE.exists():
            print(f"⚠  Skin model not found at {SKIN_TFLITE} — skipping image features")
            self.available = False
            return
        try:
            import tensorflow as tf
        except ImportError:
            print("⚠  TensorFlow not installed — skipping image features")
            self.available = False
            return

        self.tf = tf
        self.interpreter = tf.lite.Interpreter(model_path=str(SKIN_TFLITE))
        self.interpreter.allocate_tensors()
        self.input_details  = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        with open(SKIN_LABELS) as f:
            labels = json.load(f)
        self.classes = labels["classes"]
        self.symptom_mapping  = labels["symptom_mapping"]
        self.serious_threshold = labels.get("serious_threshold", 0.30)
        self.input_size = labels.get("input_size", 224)
        self.available = True

    def classify(self, image_path):
        """Returns dict with class, symptom_id, confidence, all_probs."""
        if not self.available:
            return None
        from PIL import Image
        img = Image.open(image_path).convert("RGB").resize(
            (self.input_size, self.input_size))
        arr = np.array(img, dtype=np.float32)[None, ...]   # raw [0,255] for EfficientNet

        self.interpreter.set_tensor(self.input_details[0]["index"], arr)
        self.interpreter.invoke()
        probs = self.interpreter.get_tensor(self.output_details[0]["index"])[0]

        # Apply safety threshold for "serious"
        serious_idx = self.classes.index("skin_lesion_serious") \
                      if "skin_lesion_serious" in self.classes else -1
        if serious_idx >= 0 and probs[serious_idx] >= self.serious_threshold:
            cls = "skin_lesion_serious"
        else:
            cls = self.classes[int(np.argmax(probs))]

        return {
            "class":       cls,
            "symptom_id":  self.symptom_mapping.get(cls, "sym_skin_rash"),
            "confidence":  float(probs[self.classes.index(cls)]),
            "all_probs":   {self.classes[i]: float(probs[i])
                            for i in range(len(self.classes))},
        }


# =========================================================================
# 2. PIPELINE
# =========================================================================
def run_pipeline(voice_text=None, image_path=None,
                 chips_marked=None, red_flags_marked=None,
                 patient_demographics=None, vitals=None,
                 verbose=True):
    """
    Complete app pipeline.

    Args:
      voice_text:  Hindi sentence (optional)
      image_path:  path to skin photo (optional)
      chips_marked: list of canonical symptom IDs already marked manually
      red_flags_marked: list of red-flag symptom IDs marked YES
      patient_demographics: {age, sex, has_diabetes, has_hypertension, is_smoker}
      vitals: subset of {temp_c, pulse_bpm, sbp_mmhg, dbp_mmhg, spo2_pct,
                          resp_rate, hb_gdl, hba1c_pct, random_glucose}
      verbose: print intermediate steps

    Returns:
      Final rendered dict (same as guidance_loader.render_for_screen).
    """
    chips_marked     = list(chips_marked     or [])
    red_flags_marked = list(red_flags_marked or [])
    vitals           = dict(vitals or {})
    demographics = dict(patient_demographics or {})
    demographics.setdefault("age", 30)
    demographics.setdefault("sex", "F")
    demographics.setdefault("has_diabetes", 0)
    demographics.setdefault("has_hypertension", 0)
    demographics.setdefault("is_smoker", 0)

    # ---- Load configs once ------------------------------------------------
    with open(SCHEMA_PATH) as f:
        schema = json.load(f)
    dictionary, dict_meta = load_dictionary()
    complaints = load_complaints()
    guidance   = load_guidance()

    # ---- 1. Voice extraction ---------------------------------------------
    extracted_from_voice = []
    chosen_complaint = None
    if voice_text:
        if verbose:
            print(f"\n🎤 VOICE INPUT:  \"{voice_text}\"")
        sx = extract_symptoms(voice_text, dictionary, dict_meta)
        for h in sx:
            if not h["negated"]:
                extracted_from_voice.append(h["symptom"])
        if verbose:
            print(f"   → Extracted: {extracted_from_voice}")
        complaint_pick, _ = route_to_complaint(sx, complaints)
        chosen_complaint = complaint_pick
        if verbose:
            print(f"   → Chief complaint: {complaint_pick}")
        # Auto-tick chips and red flags from voice
        if complaint_pick:
            tick = auto_tick_chips(sx, complaint_pick, complaints)
            chips_marked.extend(tick["chips_to_tick"])
            red_flags_marked.extend(tick["red_flags_to_tick"])
            chips_marked.extend(tick["extras"])

    # ---- 2. Skin image classification ------------------------------------
    if image_path:
        if verbose:
            print(f"\n📷 IMAGE INPUT:  {image_path}")
        skin_clf = SkinClassifier()
        result = skin_clf.classify(image_path)
        if result:
            if verbose:
                print(f"   → Detected: {result['class']}  "
                      f"(confidence {result['confidence']*100:.1f}%)")
                print(f"   → All probs: {result['all_probs']}")
            sym_id = result["symptom_id"].replace("sym_", "")
            chips_marked.append(sym_id)
            chosen_complaint = chosen_complaint or "skin"

    # ---- 3. De-dup symptoms ----------------------------------------------
    all_symptoms = list(set(chips_marked + red_flags_marked))
    if verbose:
        print(f"\n🩺 ALL SYMPTOMS MARKED ({len(all_symptoms)}):")
        for s in all_symptoms:
            tag = " [RED FLAG]" if s in red_flags_marked else ""
            print(f"   • {s}{tag}")

    # ---- 4. Build feature vector -----------------------------------------
    patient = {**demographics, "vitals": vitals, "symptoms_marked": all_symptoms}
    X = build_feature_vector(patient, schema)
    if verbose:
        print(f"\n📊 Feature vector: shape {X.shape}, "
              f"{int(X.sum())} non-zero values, "
              f"{len(vitals)} vitals overridden")

    # ---- 5. Model inference ----------------------------------------------
    engine = TriageEngine()
    pred = engine.predict(X)
    if verbose:
        print(f"\n🧠 MODEL OUTPUT:")
        print(f"   Triage: {pred['triage']}")
        print(f"   Top-3 diseases:")
        for d in pred["top3_diseases"]:
            print(f"     • {d['disease']:30s}  ({d['probability']*100:.1f}%)")

    # ---- 6. Red-flag override --------------------------------------------
    final_triage = apply_red_flag_override(pred["triage"],
                                            red_flags_marked, complaints)
    if verbose and final_triage != pred["triage"]:
        print(f"\n🚨 SAFETY OVERRIDE: triage bumped {pred['triage']} → {final_triage}")
    elif verbose:
        print(f"\n✓ No override needed; final triage = {final_triage}")

    # ---- 7. Guidance lookup ----------------------------------------------
    top_disease = pred["top3_diseases"][0]["disease"]
    rendered = render_for_screen(top_disease, final_triage, guidance)
    rendered["top3_diseases"] = pred["top3_diseases"]
    rendered["model_triage"]  = pred["triage"]
    rendered["red_flags"]     = red_flags_marked
    rendered["all_symptoms"]  = all_symptoms

    return rendered


# =========================================================================
# 3. TEST CASES
# =========================================================================
TEST_CASES = [
    {
        "name": "1. Hindi child fever — likely malaria, urgent",
        "voice_text": "Bachche ko teen din se bukhar aur thand lag rahi hai, ulti bhi ho rahi",
        "patient_demographics": {"age": 6, "sex": "M"},
        "vitals": {"temp_c": 39.5, "pulse_bpm": 115, "spo2_pct": 96},
    },
    {
        "name": "2. Hindi heart attack — should flag emergency",
        "voice_text": "Chati me bahut tej dard ho raha hai, thanda paseena aa raha, "
                      "haath me bhi dard",
        "patient_demographics": {"age": 58, "sex": "M",
                                  "has_diabetes": 1, "has_hypertension": 1,
                                  "is_smoker": 1},
        "vitals": {"sbp_mmhg": 145, "dbp_mmhg": 90, "pulse_bpm": 95, "spo2_pct": 94},
    },
    {
        "name": "3. Hindi stroke — FAST positive, must catch",
        "voice_text": "Munh tedha ho gaya hai, haath uth nahi raha, "
                      "saaf nahi bol pa raha",
        "patient_demographics": {"age": 65, "sex": "F", "has_hypertension": 1},
        "vitals": {"sbp_mmhg": 180, "dbp_mmhg": 110, "pulse_bpm": 88},
    },
    {
        "name": "4. Hindi cholera — severe dehydration emergency",
        "voice_text": "Pani jaisa pakhana ho raha hai baar baar, ulti bhi, "
                      "ekdum kamzor lag raha, peshab nahi aa raha",
        "patient_demographics": {"age": 35, "sex": "F"},
        "vitals": {"pulse_bpm": 130, "sbp_mmhg": 88, "spo2_pct": 95},
        "red_flags_marked": ["severe_dehydration"],
    },
    {
        "name": "5. Hindi mild viral fever — should be normal",
        "voice_text": "Halka bukhar aur sardi hai, gala kharab, body me dard",
        "patient_demographics": {"age": 28, "sex": "F"},
        "vitals": {"temp_c": 38.2, "pulse_bpm": 88, "spo2_pct": 98},
    },
]


# =========================================================================
# 4. CLI
# =========================================================================
def main():
    p = argparse.ArgumentParser(description="CureBay end-to-end demo")
    p.add_argument("--case", help="Run a pre-built test case (1-5, or 'all')")
    p.add_argument("--voice", help="Custom Hindi voice text")
    p.add_argument("--image", help="Path to skin image")
    p.add_argument("--age", type=int, default=30)
    p.add_argument("--sex", choices=["M","F"], default="F")
    p.add_argument("--diabetes",     action="store_true")
    p.add_argument("--hypertension", action="store_true")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    if args.case == "all":
        for i, case in enumerate(TEST_CASES, 1):
            print("\n" + "█"*72)
            print(f"  TEST CASE {i}: {case['name']}")
            print("█"*72)
            case_copy = {k: v for k, v in case.items() if k != "name"}
            rendered = run_pipeline(verbose=not args.quiet, **case_copy)
            pretty_print(rendered)
        return

    if args.case:
        idx = int(args.case) - 1
        if not (0 <= idx < len(TEST_CASES)):
            print(f"Case must be 1-{len(TEST_CASES)}")
            sys.exit(1)
        case = TEST_CASES[idx]
        print("\n" + "█"*72)
        print(f"  TEST CASE: {case['name']}")
        print("█"*72)
        case_copy = {k: v for k, v in case.items() if k != "name"}
        rendered = run_pipeline(verbose=not args.quiet, **case_copy)
    else:
        # Custom invocation
        demo = {
            "voice_text": args.voice or input("Enter Hindi sentence: "),
            "image_path": args.image,
            "patient_demographics": {
                "age": args.age, "sex": args.sex,
                "has_diabetes":     1 if args.diabetes else 0,
                "has_hypertension": 1 if args.hypertension else 0,
            },
        }
        rendered = run_pipeline(verbose=not args.quiet, **demo)

    pretty_print(rendered)


if __name__ == "__main__":
    main()
