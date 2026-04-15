"""
CureBay AIC 2026 — Rule-Based Synthetic Patient Dataset Generator
------------------------------------------------------------------
Generates a clinically-grounded synthetic dataset for training an
offline triage model for rural health workers (ASHA / Swasthya Mitra).

Grounding sources (cite in your pitch):
  - WHO IMCI Chart Booklet (childhood illness)
  - WHO IMAI (adult)
  - ICMR Standard Treatment Guidelines
  - MoHFW National Programmes (NVBDCP, RNTCP, NLEP, NPCDCS)
  - National Snakebite Management Protocol (MoHFW 2017)
  - NFHS-5 disease prevalence (Odisha / Chhattisgarh weighting)

Output:
  - patients.csv              (50,000 rows, fully featured)
  - disease_profiles.json     (the rulebase, auditable)
  - feature_schema.json       (column definitions for model training)

Run:   python generate_dataset.py
"""

import json
import random
import numpy as np
import pandas as pd
from pathlib import Path

RNG_SEED = 42
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)

N_SAMPLES = 50_000
OUT_DIR = Path(__file__).parent
OUT_DIR.mkdir(exist_ok=True)

# =========================================================================
# 1. MASTER SYMPTOM LIST (one-hot columns in final dataset)
# =========================================================================
SYMPTOMS = [
    # General / constitutional
    "fever", "high_fever", "chills", "sweating", "fatigue", "weakness",
    "weight_loss", "night_sweats", "loss_of_appetite",
    # Respiratory
    "cough", "dry_cough", "productive_cough", "blood_in_sputum",
    "shortness_of_breath", "chest_pain", "fast_breathing", "chest_indrawing",
    "wheezing", "sore_throat", "runny_nose",
    # GI
    "vomiting", "nausea", "diarrhea", "watery_diarrhea", "bloody_diarrhea",
    "rice_water_stool", "abdominal_pain", "constipation", "jaundice",
    "dehydration_signs", "sunken_eyes", "reduced_urine",
    # Neuro
    "headache", "severe_headache", "altered_consciousness", "seizure",
    "neck_stiffness", "facial_droop", "arm_weakness", "slurred_speech",
    "dizziness", "numbness_patch", "loss_of_sensation",
    # CVS
    "palpitations", "crushing_chest_pain", "radiating_arm_pain",
    "cold_sweat", "syncope",
    # Musculoskeletal
    "body_ache", "muscle_cramps", "joint_pain", "back_pain",
    # Skin / visible
    "skin_rash", "hypopigmented_patch", "skin_ulcer", "wound", "swelling",
    "bleeding_gums", "petechiae", "bite_mark",
    # Urinary
    "burning_urination", "frequent_urination", "dark_urine", "blood_in_urine",
    # Maternal / child
    "poor_feeding", "lethargy_infant", "yellow_skin_newborn",
    # Eye
    "eye_redness", "vision_problems",
    # ENT
    "ear_pain", "ear_discharge",
]

# =========================================================================
# 2. DISEASE RULEBASE
# Every disease has:
#   symptom_probs: {symptom: probability 0-1}
#   vitals: distributions for temp, pulse, BP, SpO2, resp_rate, Hb, HbA1c
#   age_dist: (min, max, peak)  -- triangular distribution
#   sex_skew: probability of female (0.5 = neutral)
#   red_flags: symptoms/vitals that force Emergency triage
#   default_triage: base triage level
#   prevalence_odisha: relative weight for sampling
#   source: citation
# =========================================================================

# ---- helper: normal vitals (baseline healthy adult) -----------------------
NORMAL_VITALS = {
    "temp_c":        (36.5, 37.2),
    "pulse_bpm":     (65, 90),
    "sbp_mmhg":      (110, 125),
    "dbp_mmhg":      (70, 82),
    "spo2_pct":      (97, 100),
    "resp_rate":     (14, 18),
    "hb_gdl":        (12.0, 15.5),
    "hba1c_pct":     (4.8, 5.6),
    "random_glucose":(80, 130),
}

DISEASES = {
    # ---------------------- INFECTIOUS (common rural) ----------------------
    "malaria": {
        "symptom_probs": {
            "fever":0.98,"high_fever":0.85,"chills":0.92,"sweating":0.88,
            "headache":0.70,"body_ache":0.65,"vomiting":0.45,"fatigue":0.75,
            "nausea":0.40,"loss_of_appetite":0.50,
        },
        "vitals":{"temp_c":(38.5,41.0),"pulse_bpm":(95,135),"hb_gdl":(9,12)},
        "age_dist":(2,70,25),"sex_skew":0.50,
        "red_flags":["altered_consciousness","seizure","jaundice","dark_urine"],
        "default_triage":"urgent","prevalence_odisha":0.09,
        "source":"NVBDCP National Framework for Malaria Elimination",
    },
    "dengue": {
        "symptom_probs": {
            "fever":0.97,"high_fever":0.80,"severe_headache":0.70,
            "body_ache":0.85,"joint_pain":0.75,"skin_rash":0.50,
            "nausea":0.55,"vomiting":0.45,"petechiae":0.25,"bleeding_gums":0.10,
        },
        "vitals":{"temp_c":(38.5,40.5),"pulse_bpm":(90,120)},
        "age_dist":(5,60,22),"sex_skew":0.50,
        "red_flags":["bleeding_gums","petechiae","severe_headache","altered_consciousness"],
        "default_triage":"urgent","prevalence_odisha":0.05,
        "source":"NVBDCP Dengue National Guidelines 2014",
    },
    "typhoid": {
        "symptom_probs": {
            "fever":0.95,"abdominal_pain":0.60,"headache":0.65,
            "weakness":0.70,"loss_of_appetite":0.70,"constipation":0.40,
            "diarrhea":0.30,"dry_cough":0.25,
        },
        "vitals":{"temp_c":(38.0,40.0),"pulse_bpm":(75,100)},  # relative bradycardia
        "age_dist":(5,45,18),"sex_skew":0.50,
        "red_flags":["altered_consciousness","abdominal_pain"],
        "default_triage":"urgent","prevalence_odisha":0.06,
        "source":"ICMR Enteric Fever Treatment Guidelines",
    },
    "tuberculosis": {
        "symptom_probs": {
            "cough":0.95,"productive_cough":0.70,"blood_in_sputum":0.25,
            "night_sweats":0.75,"weight_loss":0.80,"fatigue":0.70,
            "fever":0.60,"chest_pain":0.30,"loss_of_appetite":0.65,
        },
        "vitals":{"temp_c":(37.5,38.8),"hb_gdl":(9,12),"resp_rate":(18,24)},
        "age_dist":(15,65,35),"sex_skew":0.45,
        "red_flags":["blood_in_sputum","shortness_of_breath"],
        "default_triage":"urgent","prevalence_odisha":0.07,
        "source":"RNTCP / NTEP Technical Guidelines India",
    },
    "cholera": {
        "symptom_probs": {
            "watery_diarrhea":0.99,"rice_water_stool":0.80,"vomiting":0.85,
            "dehydration_signs":0.95,"muscle_cramps":0.70,"sunken_eyes":0.80,
            "reduced_urine":0.75,"weakness":0.85,"abdominal_pain":0.30,
        },
        "vitals":{"pulse_bpm":(100,140),"sbp_mmhg":(80,100),"dbp_mmhg":(50,65),
                  "temp_c":(36.0,37.2)},
        "age_dist":(1,70,15),"sex_skew":0.50,
        "red_flags":["severe_dehydration","altered_consciousness","reduced_urine"],
        "default_triage":"emergency","prevalence_odisha":0.03,
        "source":"WHO Cholera Guidelines + IDSP/MoHFW outbreak protocols",
    },
    "acute_diarrhea": {
        "symptom_probs": {
            "diarrhea":0.98,"abdominal_pain":0.55,"nausea":0.45,
            "vomiting":0.35,"fever":0.30,"dehydration_signs":0.40,
            "weakness":0.55,
        },
        "vitals":{"temp_c":(36.8,38.5),"pulse_bpm":(80,105)},
        "age_dist":(0,70,8),"sex_skew":0.50,
        "red_flags":["bloody_diarrhea","severe_dehydration","altered_consciousness","lethargy_infant"],
        "default_triage":"normal","prevalence_odisha":0.10,
        "source":"WHO IMCI Diarrhea Management",
    },
    "pneumonia": {
        "symptom_probs": {
            "cough":0.92,"fever":0.85,"fast_breathing":0.80,"chest_indrawing":0.60,
            "shortness_of_breath":0.70,"chest_pain":0.40,"productive_cough":0.55,
            "fatigue":0.55,
        },
        "vitals":{"temp_c":(38.0,40.0),"resp_rate":(28,45),"spo2_pct":(85,94),
                  "pulse_bpm":(95,130)},
        "age_dist":(0,80,5),"sex_skew":0.50,
        "red_flags":["chest_indrawing","spo2_low","altered_consciousness","cyanosis"],
        "default_triage":"urgent","prevalence_odisha":0.08,
        "source":"WHO IMCI Pneumonia Classification",
    },
    "viral_fever_uri": {
        "symptom_probs": {
            "fever":0.90,"runny_nose":0.70,"sore_throat":0.65,"cough":0.55,
            "body_ache":0.55,"headache":0.45,"fatigue":0.50,
        },
        "vitals":{"temp_c":(37.8,39.2)},
        "age_dist":(0,80,15),"sex_skew":0.50,
        "red_flags":[],"default_triage":"normal","prevalence_odisha":0.12,
        "source":"Standard Primary Care Guidelines",
    },
    "chikungunya": {
        "symptom_probs": {
            "fever":0.95,"joint_pain":0.95,"body_ache":0.80,"skin_rash":0.50,
            "headache":0.55,"fatigue":0.70,
        },
        "vitals":{"temp_c":(38.2,40.0)},
        "age_dist":(10,70,30),"sex_skew":0.50,
        "red_flags":[],"default_triage":"urgent","prevalence_odisha":0.02,
        "source":"NVBDCP Chikungunya Guidelines",
    },
    "scrub_typhus": {
        "symptom_probs": {
            "fever":0.97,"headache":0.70,"body_ache":0.65,"skin_rash":0.35,
            "wound":0.40,  # eschar proxy
            "weakness":0.70,"loss_of_appetite":0.55,
        },
        "vitals":{"temp_c":(38.5,40.5),"pulse_bpm":(95,120)},
        "age_dist":(10,65,30),"sex_skew":0.50,
        "red_flags":["altered_consciousness","shortness_of_breath","jaundice"],
        "default_triage":"urgent","prevalence_odisha":0.02,
        "source":"ICMR Scrub Typhus Treatment Guidelines",
    },
    "japanese_encephalitis": {
        "symptom_probs": {
            "high_fever":0.95,"severe_headache":0.85,"altered_consciousness":0.80,
            "seizure":0.60,"neck_stiffness":0.55,"vomiting":0.60,
        },
        "vitals":{"temp_c":(39.0,41.0),"pulse_bpm":(100,140)},
        "age_dist":(1,15,7),"sex_skew":0.45,
        "red_flags":["altered_consciousness","seizure","neck_stiffness"],
        "default_triage":"emergency","prevalence_odisha":0.01,
        "source":"NVBDCP JE Programme",
    },
    # ---------------------- NEGLECTED / REGIONAL ---------------------------
    "leprosy": {
        "symptom_probs": {
            "hypopigmented_patch":0.95,"loss_of_sensation":0.90,
            "numbness_patch":0.80,"skin_ulcer":0.25,"weakness":0.20,
        },
        "vitals":{},  # all normal
        "age_dist":(10,60,30),"sex_skew":0.40,
        "red_flags":[],"default_triage":"urgent","prevalence_odisha":0.02,
        "source":"NLEP Operational Guidelines + WHO Leprosy Classification",
    },
    "filariasis": {
        "symptom_probs": {
            "swelling":0.90,"fever":0.45,"body_ache":0.35,"skin_rash":0.20,
        },
        "vitals":{"temp_c":(36.8,38.5)},
        "age_dist":(15,70,40),"sex_skew":0.50,
        "red_flags":[],"default_triage":"urgent","prevalence_odisha":0.015,
        "source":"NVBDCP ELF Programme",
    },
    "sickle_cell_crisis": {
        "symptom_probs": {
            "body_ache":0.90,"joint_pain":0.85,"back_pain":0.70,
            "abdominal_pain":0.55,"fatigue":0.85,"jaundice":0.60,
            "shortness_of_breath":0.35,"swelling":0.30,
        },
        "vitals":{"hb_gdl":(5.5,8.5),"pulse_bpm":(95,130),"temp_c":(36.8,38.5)},
        "age_dist":(2,40,12),"sex_skew":0.50,
        "red_flags":["shortness_of_breath","altered_consciousness","chest_pain"],
        "default_triage":"emergency","prevalence_odisha":0.03,  # high in tribal Odisha
        "source":"ICMR Sickle Cell Anaemia National Programme",
    },
    # ---------------------- EMERGENCIES ------------------------------------
    "snakebite": {
        "symptom_probs": {
            "bite_mark":0.95,"swelling":0.85,"body_ache":0.50,"vomiting":0.45,
            "bleeding_gums":0.25,"altered_consciousness":0.20,
            "shortness_of_breath":0.15,"dark_urine":0.25,
            "slurred_speech":0.10,
        },
        "vitals":{"pulse_bpm":(95,140),"sbp_mmhg":(85,120)},
        "age_dist":(5,65,28),"sex_skew":0.40,
        "red_flags":["bleeding_gums","altered_consciousness","shortness_of_breath","dark_urine"],
        "default_triage":"emergency","prevalence_odisha":0.02,
        "source":"National Snakebite Management Protocol, MoHFW 2017",
    },
    "acute_mi": {
        "symptom_probs": {
            "crushing_chest_pain":0.90,"radiating_arm_pain":0.70,
            "cold_sweat":0.75,"shortness_of_breath":0.65,"nausea":0.50,
            "palpitations":0.45,"syncope":0.20,
        },
        "vitals":{"pulse_bpm":(55,120),"sbp_mmhg":(90,170),"spo2_pct":(90,98)},
        "age_dist":(35,85,60),"sex_skew":0.35,
        "red_flags":["crushing_chest_pain","radiating_arm_pain","cold_sweat","syncope"],
        "default_triage":"emergency","prevalence_odisha":0.015,
        "source":"ICMR Cardiovascular Disease Guidelines",
    },
    "stroke": {
        "symptom_probs": {
            "facial_droop":0.75,"arm_weakness":0.80,"slurred_speech":0.70,
            "altered_consciousness":0.40,"severe_headache":0.30,
            "vision_problems":0.25,"dizziness":0.35,
        },
        "vitals":{"sbp_mmhg":(150,210),"dbp_mmhg":(95,125),"pulse_bpm":(70,110)},
        "age_dist":(45,90,65),"sex_skew":0.45,
        "red_flags":["facial_droop","arm_weakness","slurred_speech","altered_consciousness"],
        "default_triage":"emergency","prevalence_odisha":0.012,
        "source":"Indian Stroke Association Guidelines",
    },
    "heat_stroke": {
        "symptom_probs": {
            "high_fever":0.90,"altered_consciousness":0.60,"headache":0.65,
            "nausea":0.50,"vomiting":0.35,"seizure":0.15,"weakness":0.75,
        },
        "vitals":{"temp_c":(40.0,42.0),"pulse_bpm":(110,150),"sbp_mmhg":(85,110)},
        "age_dist":(5,85,40),"sex_skew":0.45,
        "red_flags":["altered_consciousness","seizure","high_fever"],
        "default_triage":"emergency","prevalence_odisha":0.01,
        "source":"NDMA Heat Wave Guidelines India",
    },
    # ---------------------- CHRONIC / NCD ----------------------------------
    "type2_diabetes_uncontrolled": {
        "symptom_probs": {
            "frequent_urination":0.80,"fatigue":0.70,"weight_loss":0.45,
            "vision_problems":0.35,"weakness":0.55,"numbness_patch":0.25,
            "wound":0.20,
        },
        "vitals":{"hba1c_pct":(7.5,13.0),"random_glucose":(220,450),
                  "sbp_mmhg":(125,160)},
        "age_dist":(30,80,55),"sex_skew":0.50,
        "red_flags":["altered_consciousness","shortness_of_breath"],  # DKA
        "default_triage":"urgent","prevalence_odisha":0.05,
        "source":"ICMR Diabetes Guidelines + NPCDCS",
    },
    "hypertension_uncontrolled": {
        "symptom_probs": {
            "headache":0.55,"dizziness":0.45,"palpitations":0.30,
            "chest_pain":0.20,"vision_problems":0.20,
        },
        "vitals":{"sbp_mmhg":(160,210),"dbp_mmhg":(100,125),"pulse_bpm":(75,105)},
        "age_dist":(35,85,55),"sex_skew":0.50,
        "red_flags":["severe_headache","vision_problems","chest_pain","altered_consciousness"],
        "default_triage":"urgent","prevalence_odisha":0.07,
        "source":"ICMR-NCD Hypertension Guidelines / NPCDCS",
    },
    "iron_deficiency_anemia": {
        "symptom_probs": {
            "fatigue":0.85,"weakness":0.80,"shortness_of_breath":0.35,
            "palpitations":0.30,"dizziness":0.40,"headache":0.35,
        },
        "vitals":{"hb_gdl":(5.5,10.5),"pulse_bpm":(85,115)},
        "age_dist":(10,55,25),"sex_skew":0.75,
        "red_flags":["shortness_of_breath","chest_pain","syncope"],
        "default_triage":"normal","prevalence_odisha":0.10,
        "source":"Anemia Mukt Bharat / MoHFW",
    },
    "copd_exacerbation": {
        "symptom_probs": {
            "shortness_of_breath":0.95,"cough":0.85,"wheezing":0.75,
            "productive_cough":0.70,"chest_pain":0.30,"fatigue":0.60,
        },
        "vitals":{"spo2_pct":(82,92),"resp_rate":(22,34),"pulse_bpm":(90,125)},
        "age_dist":(45,85,62),"sex_skew":0.40,
        "red_flags":["altered_consciousness","spo2_low","cyanosis"],
        "default_triage":"urgent","prevalence_odisha":0.04,
        "source":"ICMR COPD Guidelines / GOLD India",
    },
    # ---------------------- MATERNAL / CHILD -------------------------------
    "severe_pneumonia_child": {
        "symptom_probs": {
            "cough":0.95,"fast_breathing":0.95,"chest_indrawing":0.90,
            "fever":0.80,"poor_feeding":0.70,"lethargy_infant":0.55,
        },
        "vitals":{"resp_rate":(50,75),"spo2_pct":(80,92),"temp_c":(38.0,40.0)},
        "age_dist":(0,5,1),"sex_skew":0.50,
        "red_flags":["chest_indrawing","lethargy_infant","spo2_low"],
        "default_triage":"emergency","prevalence_odisha":0.03,
        "source":"WHO IMCI Severe Pneumonia",
    },
    "neonatal_jaundice": {
        "symptom_probs": {
            "yellow_skin_newborn":0.98,"poor_feeding":0.55,"lethargy_infant":0.50,
        },
        "vitals":{},
        "age_dist":(0,1,0),"sex_skew":0.50,
        "red_flags":["lethargy_infant","poor_feeding","seizure"],
        "default_triage":"urgent","prevalence_odisha":0.02,
        "source":"WHO IMCI Newborn Care",
    },
    "severe_dehydration_child": {
        "symptom_probs": {
            "diarrhea":0.95,"vomiting":0.65,"sunken_eyes":0.90,
            "lethargy_infant":0.75,"reduced_urine":0.85,"dehydration_signs":0.95,
            "poor_feeding":0.60,
        },
        "vitals":{"pulse_bpm":(120,160),"sbp_mmhg":(70,90),"resp_rate":(35,55)},
        "age_dist":(0,5,2),"sex_skew":0.50,
        "red_flags":["lethargy_infant","altered_consciousness","sunken_eyes"],
        "default_triage":"emergency","prevalence_odisha":0.025,
        "source":"WHO IMCI Plan C Dehydration",
    },
    # ---------------------- COMMON COMPLAINTS ------------------------------
    "gastritis": {
        "symptom_probs": {
            "abdominal_pain":0.90,"nausea":0.60,"vomiting":0.35,
            "loss_of_appetite":0.50,
        },
        "vitals":{},
        "age_dist":(15,70,35),"sex_skew":0.50,
        "red_flags":["bloody_diarrhea","altered_consciousness"],
        "default_triage":"normal","prevalence_odisha":0.06,
        "source":"Standard Primary Care Guidelines",
    },
    "uti": {
        "symptom_probs": {
            "burning_urination":0.90,"frequent_urination":0.80,
            "abdominal_pain":0.40,"fever":0.35,"blood_in_urine":0.15,
        },
        "vitals":{"temp_c":(37.2,38.8)},
        "age_dist":(15,75,32),"sex_skew":0.80,
        "red_flags":["back_pain","high_fever","vomiting"],
        "default_triage":"normal","prevalence_odisha":0.04,
        "source":"ICMR UTI Management Guidelines",
    },
    "migraine": {
        "symptom_probs": {
            "severe_headache":0.90,"nausea":0.55,"vomiting":0.25,
            "vision_problems":0.30,
        },
        "vitals":{},
        "age_dist":(15,55,30),"sex_skew":0.70,
        "red_flags":["altered_consciousness","facial_droop","arm_weakness","neck_stiffness"],
        "default_triage":"normal","prevalence_odisha":0.03,
        "source":"Indian Headache Society Guidelines",
    },
}

# =========================================================================
# 3. COMORBIDITY LOGIC
# Diabetes and hypertension modify presentation and risk
# =========================================================================
COMORBIDITY_PREVALENCE_BY_AGE = {
    # (age_low, age_high): {comorbid: prob}
    (0, 18):  {"diabetes": 0.005, "hypertension": 0.005, "smoker": 0.0},
    (18, 35): {"diabetes": 0.04,  "hypertension": 0.08,  "smoker": 0.15},
    (35, 55): {"diabetes": 0.15,  "hypertension": 0.25,  "smoker": 0.22},
    (55, 100):{"diabetes": 0.25,  "hypertension": 0.45,  "smoker": 0.18},
}

def sample_comorbidities(age):
    for (lo, hi), probs in COMORBIDITY_PREVALENCE_BY_AGE.items():
        if lo <= age < hi:
            return {
                "has_diabetes":     int(random.random() < probs["diabetes"]),
                "has_hypertension": int(random.random() < probs["hypertension"]),
                "is_smoker":        int(random.random() < probs["smoker"]),
            }
    return {"has_diabetes":0,"has_hypertension":0,"is_smoker":0}

# =========================================================================
# 4. VITAL SAMPLING
# =========================================================================
def sample_uniform(lo, hi):
    return round(random.uniform(lo, hi), 1)

def sample_vitals(disease_vitals, comorbid):
    """Sample each vital: use disease-specific range if defined, else normal.
       Then apply comorbidity shifts."""
    v = {}
    for key, (n_lo, n_hi) in NORMAL_VITALS.items():
        if key in disease_vitals:
            lo, hi = disease_vitals[key]
        else:
            lo, hi = n_lo, n_hi
        v[key] = sample_uniform(lo, hi)

    # comorbid shifts
    if comorbid["has_hypertension"]:
        v["sbp_mmhg"] = round(v["sbp_mmhg"] + random.uniform(10, 30), 1)
        v["dbp_mmhg"] = round(v["dbp_mmhg"] + random.uniform(5, 15), 1)
    if comorbid["has_diabetes"]:
        v["hba1c_pct"]      = round(max(v["hba1c_pct"], random.uniform(6.5, 10.0)), 1)
        v["random_glucose"] = round(max(v["random_glucose"], random.uniform(160, 320)), 1)

    return v

# =========================================================================
# 5. TRIAGE LOGIC (rule-based, auditable)
# =========================================================================
def compute_triage(symptoms_present, vitals, age, disease_info, comorbid):
    """
    Returns one of: emergency, urgent, normal
    Logic:
      1. Any disease-specific red flag symptom -> emergency
      2. Critical vitals -> emergency
      3. Default disease triage
      4. Comorbidities (diabetes/HTN) bump 'normal' -> 'urgent' for infections
    """
    red = set(disease_info.get("red_flags", []))
    if red & set(symptoms_present):
        return "emergency"

    # Critical vitals -> emergency
    if vitals.get("spo2_pct", 100) < 90:          return "emergency"
    if vitals.get("temp_c", 37) >= 40.0:           return "emergency"
    if vitals.get("sbp_mmhg", 120) < 90:           return "emergency"
    if vitals.get("sbp_mmhg", 120) > 200:          return "emergency"
    if vitals.get("pulse_bpm", 80) > 140:          return "emergency"
    if vitals.get("pulse_bpm", 80) < 45:           return "emergency"
    if vitals.get("resp_rate", 16) > 30 and age > 5: return "emergency"
    if vitals.get("resp_rate", 16) > 50 and age <= 5: return "emergency"
    if vitals.get("hb_gdl", 13) < 6.0:             return "emergency"
    if vitals.get("random_glucose", 100) > 400:    return "emergency"
    if vitals.get("random_glucose", 100) < 55:     return "emergency"

    triage = disease_info.get("default_triage", "normal")

    # Comorbidity escalation
    if triage == "normal" and (comorbid["has_diabetes"] or comorbid["has_hypertension"]):
        if random.random() < 0.4:  # 40% of the time comorbid patients escalate
            triage = "urgent"

    # Age-based escalation (infants + elderly more fragile)
    if triage == "normal" and (age < 2 or age > 70):
        if random.random() < 0.3:
            triage = "urgent"

    return triage

# =========================================================================
# 6. PATIENT SAMPLING
# =========================================================================
def sample_age(age_dist):
    lo, hi, peak = age_dist
    age = int(np.random.triangular(lo, peak, hi))
    return max(0, min(100, age))

def sample_disease():
    names = list(DISEASES.keys())
    weights = np.array([DISEASES[n]["prevalence_odisha"] for n in names])
    weights = weights / weights.sum()
    return np.random.choice(names, p=weights)

def generate_patient():
    disease_name = sample_disease()
    disease = DISEASES[disease_name]

    age = sample_age(disease["age_dist"])
    sex = "F" if random.random() < disease["sex_skew"] else "M"
    comorbid = sample_comorbidities(age)

    # Sample symptoms from disease profile
    symptoms_present = []
    for sym, prob in disease["symptom_probs"].items():
        if random.random() < prob:
            symptoms_present.append(sym)

    # Inject realistic noise:
    # 12% atypical - add 1-2 random unrelated symptoms
    if random.random() < 0.12:
        extras = random.sample(SYMPTOMS, k=random.randint(1,2))
        symptoms_present.extend(extras)

    # 8% missing - drop 1 symptom if any exist
    if random.random() < 0.08 and len(symptoms_present) > 1:
        symptoms_present.pop(random.randrange(len(symptoms_present)))

    symptoms_present = list(set(symptoms_present))

    vitals = sample_vitals(disease["vitals"], comorbid)
    triage = compute_triage(symptoms_present, vitals, age, disease, comorbid)

    # Build row
    row = {
        "patient_id": None,  # filled later
        "age": age,
        "sex": sex,
        "has_diabetes": comorbid["has_diabetes"],
        "has_hypertension": comorbid["has_hypertension"],
        "is_smoker": comorbid["is_smoker"],
    }
    row.update(vitals)
    # one-hot symptoms
    for s in SYMPTOMS:
        row[f"sym_{s}"] = int(s in symptoms_present)
    row["disease"] = disease_name
    row["triage"] = triage
    return row

# =========================================================================
# 7. MAIN
# =========================================================================
def main():
    print(f"Generating {N_SAMPLES} synthetic patients...")
    print(f"  Diseases in rulebase: {len(DISEASES)}")
    print(f"  Symptom features:     {len(SYMPTOMS)}")

    rows = []
    for i in range(N_SAMPLES):
        r = generate_patient()
        r["patient_id"] = f"P{i+1:06d}"
        rows.append(r)
        if (i+1) % 10000 == 0:
            print(f"  ...{i+1:,} rows")

    df = pd.DataFrame(rows)

    # Column ordering for readability
    demo_cols = ["patient_id","age","sex","has_diabetes","has_hypertension","is_smoker"]
    vital_cols = list(NORMAL_VITALS.keys())
    sym_cols = [c for c in df.columns if c.startswith("sym_")]
    label_cols = ["disease","triage"]
    df = df[demo_cols + vital_cols + sym_cols + label_cols]

    # Save CSV
    csv_path = OUT_DIR / "patients.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✔ Saved dataset: {csv_path}  ({len(df):,} rows × {len(df.columns)} cols)")

    # Save rulebase (for audit trail - show judges)
    profile_path = OUT_DIR / "disease_profiles.json"
    with open(profile_path, "w") as f:
        json.dump(DISEASES, f, indent=2, default=str)
    print(f"✔ Saved rulebase:  {profile_path}")

    # Save schema
    schema = {
        "demographic_features": demo_cols[1:],   # minus patient_id
        "vital_features":       vital_cols,
        "symptom_features":     sym_cols,
        "targets":              label_cols,
        "n_diseases":           len(DISEASES),
        "n_symptoms":           len(SYMPTOMS),
        "total_features_for_model": len(demo_cols[1:]) + len(vital_cols) + len(sym_cols),
    }
    schema_path = OUT_DIR / "feature_schema.json"
    with open(schema_path, "w") as f:
        json.dump(schema, f, indent=2)
    print(f"✔ Saved schema:    {schema_path}")

    # Summary report
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    print("\nTriage distribution:")
    print(df["triage"].value_counts().to_string())
    print(f"\nDisease distribution (top 15):")
    print(df["disease"].value_counts().head(15).to_string())
    print(f"\nAge:  mean={df['age'].mean():.1f}  median={df['age'].median():.0f}")
    print(f"Sex:  {dict(df['sex'].value_counts())}")
    print(f"Diabetes prevalence:     {df['has_diabetes'].mean()*100:.1f}%")
    print(f"Hypertension prevalence: {df['has_hypertension'].mean()*100:.1f}%")
    print(f"\nTotal features for ML model: {schema['total_features_for_model']}")
    print("="*60)

if __name__ == "__main__":
    main()
