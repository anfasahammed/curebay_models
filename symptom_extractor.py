"""
CureBay — Colloquial Symptom Extractor
---------------------------------------
Takes raw voice transcript (Hindi/Odia/English/mix) and returns:
  - chosen chief complaint (best guess)
  - list of canonical symptom IDs to auto-tick
  - confidence map per symptom

Pipeline:
  1. Normalize text (lowercase, strip punctuation)
  2. Phrase match (multi-word, higher priority)
  3. Keyword match (single-word)
  4. Negation check — skip a symptom if "nahi/nai" appears within
     `window_size` words BEFORE its match
  5. Resolve conflicts using priority field
  6. Drop symptoms also negated downstream

Run:
    python symptom_extractor.py     # demo
"""

import re
from pathlib import Path
import yaml

HERE = Path.cwd()
DICT_PATH    = HERE / "symptom_dictionary.yaml"
COMPLAINTS   = HERE / "chief_complaints.yaml"

# =========================================================================
# 1. LOAD
# =========================================================================
def load_dictionary():
    with open(DICT_PATH, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    meta = {
        "negation_words": [w.lower() for w in d.pop("__negation_words__")],
        "window_size":    d.pop("__window_size__", 4),
    }
    return d, meta

def load_complaints():
    with open(COMPLAINTS, encoding="utf-8") as f:
        return yaml.safe_load(f)

# =========================================================================
# 2. NORMALIZATION
# =========================================================================
PUNCT_RE = re.compile(r"[।.,!?;:\"'()\[\]{}]+")
WS_RE    = re.compile(r"\s+")

def normalize(text):
    """lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = PUNCT_RE.sub(" ", text)
    text = WS_RE.sub(" ", text).strip()
    return text

# =========================================================================
# 3. NEGATION CHECK
# =========================================================================
def is_negated(text, match_start, neg_words, window):
    """
    Check if the symptom match is preceded by a negation word.
    For Hindi grammar accuracy: only negate if 'nahi/nai' is the LAST
    word immediately before the symptom (not anywhere in the window).
    This prevents 'haath uth nahi raha' from negating a later phrase.
    """
    before = text[:match_start].strip().split()[-window:]
    if not before:
        return False
    return before[-1] in neg_words

# =========================================================================
# 4. EXTRACTION
# =========================================================================
def extract_symptoms(transcript, dictionary=None, meta=None):
    """
    Returns list of dicts:
      [{"symptom": "fever", "matched": "jwara heuchhi",
        "negated": False, "priority": 2, "confidence": 0.9}, ...]
    Sorted by priority desc, then confidence desc.
    """
    if dictionary is None:
        dictionary, meta = load_dictionary()

    text = " " + normalize(transcript) + " "   # pad for word-boundary checks
    found = []

    for symptom_id, info in dictionary.items():
        if symptom_id.startswith("__"):  # skip meta keys
            continue
        priority = info.get("priority", 1)
        negation_safe = info.get("negation_safe", False)

        # PHRASE matches first (higher confidence)
        for phrase in info.get("phrases", []):
            p = normalize(phrase)
            for m in re.finditer(re.escape(p), text):
                negated = is_negated(text, m.start(), meta["negation_words"],
                                     meta["window_size"])
                found.append({
                    "symptom":    symptom_id,
                    "matched":    phrase,
                    "negated":    negated,
                    "priority":   priority,
                    "confidence": 0.9,
                    "type":       "phrase",
                })

        # KEYWORD matches (slightly lower confidence)
        for kw in info.get("keywords", []):
            k = normalize(kw)
            # ALWAYS require word boundaries on keywords — prevents
            # 'thand' matching inside 'thanda', 'jala' inside 'jalan' etc.
            if " " in k:
                pattern = re.escape(k)             # multi-word: as-is
            else:
                pattern = r"\b" + re.escape(k) + r"\b"
            for m in re.finditer(pattern, text):
                # Negation check applies to ALL keywords (safer to drop
                # than to falsely tick a symptom)
                negated = is_negated(text, m.start(), meta["negation_words"],
                                     meta["window_size"])
                found.append({
                    "symptom":    symptom_id,
                    "matched":    kw,
                    "negated":    negated,
                    "priority":   priority,
                    "confidence": 0.7,
                    "type":       "keyword",
                })

    # ---- de-duplicate: keep highest-confidence entry per symptom ---------
    best = {}
    for hit in found:
        sid = hit["symptom"]
        if sid not in best or hit["confidence"] > best[sid]["confidence"]:
            best[sid] = hit
        elif hit["confidence"] == best[sid]["confidence"]:
            # phrase beats keyword
            if hit["type"] == "phrase":
                best[sid] = hit

    # ---- drop negated -----------------------------------------------------
    result = [h for h in best.values() if not h["negated"]]

    # ---- sort -------------------------------------------------------------
    result.sort(key=lambda h: (-h["priority"], -h["confidence"]))
    return result

# =========================================================================
# 5. ROUTE TO CHIEF COMPLAINT (which icon to highlight)
# =========================================================================
def route_to_complaint(extracted_symptoms, complaints_yaml):
    """
    Given extracted symptoms, pick the chief complaint whose chips
    cover the most extracted symptoms. Returns (complaint_key, score).
    """
    sym_ids = {h["symptom"] for h in extracted_symptoms}
    best, best_score = None, 0
    for ckey, c in complaints_yaml["complaints"].items():
        chip_ids   = {chip["id"] for chip in c.get("primary_chips", [])}
        rf_ids     = {rf["id"]   for rf   in c.get("red_flags", [])}
        score = len(sym_ids & chip_ids) * 2 + len(sym_ids & rf_ids) * 3
        if score > best_score:
            best, best_score = ckey, score
    return best, best_score

# =========================================================================
# 6. AUTO-TICK CHIPS (the UX payoff)
# =========================================================================
def auto_tick_chips(extracted_symptoms, complaint_key, complaints_yaml):
    """
    Given the chosen complaint, return:
      - chips_to_tick:  list of chip ids that match extracted symptoms
      - red_flags_to_tick: same for red-flag screen
      - extras:         symptoms found that DON'T appear in this complaint
                        (the worker can still review them on a "more" tab)
    """
    sym_ids = {h["symptom"] for h in extracted_symptoms}
    c = complaints_yaml["complaints"][complaint_key]

    chip_ids = {chip["id"] for chip in c.get("primary_chips", [])}
    rf_ids   = {rf["id"]   for rf   in c.get("red_flags", [])}

    chips_to_tick      = list(sym_ids & chip_ids)
    red_flags_to_tick  = list(sym_ids & rf_ids)
    extras             = list(sym_ids - chip_ids - rf_ids)

    return {
        "chips_to_tick":     chips_to_tick,
        "red_flags_to_tick": red_flags_to_tick,
        "extras":            extras,
    }

# =========================================================================
# 7. DEMO
# =========================================================================
def demo():
    print("="*70)
    print("CureBay Colloquial Symptom Extractor — Demo")
    print("="*70)

    dictionary, meta = load_dictionary()
    complaints = load_complaints()
    n_sym = len([k for k in dictionary if not k.startswith("__")])
    print(f"\nDictionary: {n_sym} canonical symptoms")
    print(f"Negation window: {meta['window_size']} words")

    samples = [
        # (description, transcript)
        ("Hindi child fever case",
         "Bachche ko teen din se bukhar aur thand lag rahi hai, ulti bhi ho rahi"),

        ("Hindi adult chest pain (heart attack)",
         "Chati me bahut tej dard ho raha hai, thanda paseena aa raha, haath me bhi dard"),

        ("Hindi stroke",
         "Munh tedha ho gaya hai, haath uth nahi raha, saaf nahi bol pa raha"),

        ("Hindi cholera",
         "Pani jaisa pakhana ho raha hai baar baar, ulti bhi, ekdum kamzor lag raha"),

        ("Hindi snake bite",
         "Saanp ne kata hai, pair me sujan aa gayi, ulti ho rahi"),

        ("Negation handling test",
         "Bukhar nahi hai, lekin sir me dard hai aur ulti ho rahi hai"),

        ("Hindi pregnant emergency",
         "Garbhini hai, khoon aa raha hai aur sir me bahut dard"),

        ("Hindi viral fever",
         "Halka bukhar aur sardi hai, gala kharab, body me dard"),
    ]

    for desc, transcript in samples:
        print("\n" + "─"*70)
        print(f"📝 {desc}")
        print(f"   Transcript: \"{transcript}\"")

        sx = extract_symptoms(transcript, dictionary, meta)
        print(f"\n   Extracted symptoms ({len(sx)}):")
        for h in sx:
            mark = "❌ NEG" if h["negated"] else "✓"
            print(f"     {mark}  {h['symptom']:25s}  "
                  f"(matched: '{h['matched']}', conf={h['confidence']}, "
                  f"prio={h['priority']})")

        complaint, score = route_to_complaint(sx, complaints)
        print(f"\n   → Chief complaint route: {complaint}  (score={score})")

        if complaint:
            tick = auto_tick_chips(sx, complaint, complaints)
            print(f"   → Auto-tick chips:      {tick['chips_to_tick']}")
            print(f"   → Auto-tick red flags:  {tick['red_flags_to_tick']}")
            if tick["extras"]:
                print(f"   → Extra symptoms (more tab): {tick['extras']}")

    print("\n" + "="*70)


if __name__ == "__main__":
    demo()
