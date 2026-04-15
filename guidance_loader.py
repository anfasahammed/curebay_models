"""
CureBay — Treatment Guidance Loader & Demo
-------------------------------------------
- Loads treatment_guidance.yaml
- Validates that every disease in the rulebase has a guidance block
- Provides a clean lookup function for the app
- Demos sample triage outputs

Usage in your Android backend (or Flutter via flutter_yaml):
    guidance = load_guidance()
    block = guidance["snakebite"]
    # render block.do_now, block.do_not, block.refer_to, ...

Run:
    pip install pyyaml
    python guidance_loader.py
"""

import json
import sys
from pathlib import Path
import yaml

HERE = Path.cwd()
GUIDANCE_PATH = HERE / "treatment_guidance.yaml"
PROFILES_PATH = HERE / "disease_profiles.json"   # produced by generate_dataset.py

def load_guidance(path=GUIDANCE_PATH):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

def validate_against_dataset(guidance, profiles_path=PROFILES_PATH):
    """Make sure every disease in the model has a guidance block."""
    if not profiles_path.exists():
        print(f"⚠ {profiles_path} not found — skipping validation")
        return
    with open(profiles_path) as f:
        profiles = json.load(f)
    missing = [d for d in profiles if d not in guidance]
    extra   = [d for d in guidance if d not in profiles]
    if missing:
        print(f"❌ MISSING guidance for diseases: {missing}")
    if extra:
        print(f"⚠ Extra guidance blocks (not in model): {extra}")
    if not missing and not extra:
        print(f"✔ All {len(profiles)} model diseases have guidance blocks.")

def lookup(disease_key, guidance=None):
    """Get the guidance block for a disease. Returns None if not found."""
    if guidance is None:
        guidance = load_guidance()
    return guidance.get(disease_key)

def render_for_screen(disease_key, model_triage, guidance=None):
    """
    Returns a dict the Flutter app can render directly.
    model_triage overrides the YAML default if model says it's worse
    (e.g. malaria with red flags -> emergency overrides default 'urgent').
    """
    block = lookup(disease_key, guidance)
    if not block:
        return {
            "error": f"No guidance for '{disease_key}'",
            "fallback": "Refer to nearest PHC/CHC for evaluation.",
        }
    final_triage = escalate(block.get("triage_level", "normal"), model_triage)
    return {
        "disease":       disease_key,
        "triage":        final_triage,
        "color":         {"emergency":"🔴","urgent":"🟠","normal":"🟢"}[final_triage],
        "what_it_is":    block.get("what_it_is", ""),
        "do_now":        block.get("do_now", []),
        "do_not":        block.get("do_not", []),
        "medicines":     block.get("medicines", []),
        "refer_to":      block.get("refer_to", ""),
        "tell_facility": block.get("tell_facility", []),
        "watch_for":     block.get("watch_for", []),
        "home_care":     block.get("home_care", []),
        "follow_up":     block.get("follow_up", ""),
        "source":        block.get("source", ""),
    }

def escalate(default, model_predicted):
    """Triage escalation: take the more severe of the two."""
    rank = {"normal":0, "urgent":1, "emergency":2}
    if rank.get(model_predicted, 0) > rank.get(default, 0):
        return model_predicted
    return default

def pretty_print(rendered):
    color = rendered["color"]
    print(f"\n{'='*68}")
    print(f"{color}  {rendered['disease'].upper()}  —  TRIAGE: {rendered['triage'].upper()}")
    print(f"{'='*68}")
    print(f"\n📋  {rendered['what_it_is']}\n")

    if rendered["do_now"]:
        print("✅ DO NOW:")
        for item in rendered["do_now"]:
            print(f"   • {item}")

    if rendered["do_not"]:
        print("\n❌ DO NOT:")
        for item in rendered["do_not"]:
            print(f"   • {item}")

    if rendered["medicines"]:
        print("\n💊 MEDICINES (per ASHA authorization):")
        for item in rendered["medicines"]:
            print(f"   • {item}")

    print(f"\n🏥 REFER TO: {rendered['refer_to']}")

    if rendered["tell_facility"]:
        print("\n📞 TELL THE FACILITY:")
        for item in rendered["tell_facility"]:
            print(f"   • {item}")

    if rendered["watch_for"]:
        print("\n⚠  WATCH FOR (warning signs):")
        for item in rendered["watch_for"]:
            print(f"   • {item}")

    if rendered["home_care"]:
        print("\n🏠 HOME CARE:")
        for item in rendered["home_care"]:
            print(f"   • {item}")

    if rendered["follow_up"]:
        print(f"\n🔁 FOLLOW UP: {rendered['follow_up']}")

    print(f"\n📚 Source: {rendered['source']}")
    print(f"{'='*68}\n")


# =============================================================================
# DEMO
# =============================================================================
if __name__ == "__main__":
    print("Loading guidance...")
    g = load_guidance()
    print(f"Loaded {len(g)} disease guidance blocks.\n")

    print("Validating against model rulebase...")
    validate_against_dataset(g)

    # Demo: simulate three model outputs the app might receive
    print("\n" + "="*68)
    print("DEMO: rendering 3 sample model outputs")
    print("="*68)

    samples = [
        ("snakebite",                 "emergency"),  # model says emergency, default emergency
        ("malaria",                   "emergency"),  # default urgent, but red flags pushed to emergency
        ("viral_fever_uri",           "normal"),     # mild case
    ]
    for disease, predicted_triage in samples:
        rendered = render_for_screen(disease, predicted_triage, g)
        pretty_print(rendered)
