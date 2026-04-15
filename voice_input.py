"""
CureBay AIC 2026 — Offline Hindi Voice Input
=============================================
Records audio from microphone, transcribes OFFLINE using Vosk Hindi model,
then feeds the transcript into the symptom extractor pipeline.

This script proves the voice pipeline works end-to-end on a laptop.
The same Vosk Hindi model is then embedded in the Flutter APK for Android.

==================== SETUP ====================
pip install vosk sounddevice numpy pyyaml

Download Vosk Hindi model (~50 MB, do this ONCE):
    https://alphacephei.com/vosk/models/vosk-model-small-hi-0.22.zip

Unzip into ./models/vosk/  so you have:
    ./models/vosk/vosk-model-small-hi-0.22/

==================== USAGE ====================

1. Live mic input (press Ctrl-C to stop):
     python voice_input.py --live

2. Transcribe an existing WAV file (16kHz mono):
     python voice_input.py --file sample.wav

3. End-to-end: voice -> transcript -> symptom extraction -> chip ticks:
     python voice_input.py --live --extract
"""

import argparse
import json
import queue
import sys
from pathlib import Path

try:
    import sounddevice as sd
except ImportError:
    print("ERROR: install sounddevice:  pip install sounddevice")
    sys.exit(1)

try:
    from vosk import Model, KaldiRecognizer, SetLogLevel
    SetLogLevel(-1)  # silence Vosk noise
except ImportError:
    print("ERROR: install vosk:  pip install vosk")
    sys.exit(1)

# Reuse the symptom extractor we already built
HERE = Path(__file__).parent if "__file__" in dir() else Path.cwd()
sys.path.insert(0, str(HERE))
from symptom_extractor import (
    extract_symptoms, route_to_complaint, auto_tick_chips,
    load_dictionary, load_complaints,
)

# =========================================================================
# CONFIG
# =========================================================================
SAMPLE_RATE = 16000   # Vosk requires 16 kHz mono
MODEL_PATH = HERE / "models" / "vosk" / "vosk-model-small-hi-0.22"

# =========================================================================
# 1. LOAD MODEL
# =========================================================================
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Vosk Hindi model not found at {MODEL_PATH}.\n\n"
            f"Download from:\n"
            f"  https://alphacephei.com/vosk/models/vosk-model-small-hi-0.22.zip\n"
            f"Unzip into:\n"
            f"  {MODEL_PATH.parent}/"
        )
    print(f"Loading Vosk Hindi model: {MODEL_PATH.name} ...")
    return Model(str(MODEL_PATH))

# =========================================================================
# 2. LIVE MIC TRANSCRIPTION
# =========================================================================
def transcribe_live(model, max_seconds=20):
    """
    Records from default microphone until silence or max_seconds.
    Streams audio into Vosk and returns the final transcript.
    """
    rec = KaldiRecognizer(model, SAMPLE_RATE)
    rec.SetWords(True)

    audio_q = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(status, file=sys.stderr)
        audio_q.put(bytes(indata))

    print("\n🎤  Listening... (speak now in Hindi, press Ctrl+C to stop)")
    transcript_parts = []

    try:
        with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=8000,
                               dtype='int16', channels=1, callback=callback):
            seconds = 0
            while seconds < max_seconds:
                data = audio_q.get()
                if rec.AcceptWaveform(data):
                    res = json.loads(rec.Result())
                    if res.get("text"):
                        print(f"  …{res['text']}")
                        transcript_parts.append(res["text"])
                seconds += len(data) / (SAMPLE_RATE * 2)  # int16 = 2 bytes
    except KeyboardInterrupt:
        print("\n[stopped]")

    final = json.loads(rec.FinalResult())
    if final.get("text"):
        transcript_parts.append(final["text"])

    return " ".join(transcript_parts).strip()

# =========================================================================
# 3. FILE TRANSCRIPTION
# =========================================================================
def transcribe_file(model, wav_path):
    """Transcribe a 16kHz mono WAV file."""
    import wave
    wf = wave.open(str(wav_path), 'rb')
    assert wf.getframerate() == SAMPLE_RATE, \
        f"WAV must be 16kHz mono — got {wf.getframerate()} Hz, {wf.getnchannels()} ch"

    rec = KaldiRecognizer(model, SAMPLE_RATE)
    rec.SetWords(True)

    transcript_parts = []
    while True:
        data = wf.readframes(4000)
        if not data:
            break
        if rec.AcceptWaveform(data):
            res = json.loads(rec.Result())
            if res.get("text"):
                transcript_parts.append(res["text"])
    final = json.loads(rec.FinalResult())
    if final.get("text"):
        transcript_parts.append(final["text"])
    return " ".join(transcript_parts).strip()

# =========================================================================
# 4. END-TO-END (transcript -> chips)
# =========================================================================
def run_full_pipeline(transcript):
    """voice transcript -> symptom extraction -> chief complaint -> chips"""
    if not transcript.strip():
        print("⚠ Empty transcript.")
        return

    print(f"\n📝  Transcript: \"{transcript}\"")

    dictionary, meta = load_dictionary()
    complaints = load_complaints()

    sx = extract_symptoms(transcript, dictionary, meta)
    print(f"\n🩺  Extracted symptoms ({len(sx)}):")
    for h in sx:
        if not h["negated"]:
            print(f"    ✓ {h['symptom']:25s}  (matched: '{h['matched']}')")

    complaint, score = route_to_complaint(sx, complaints)
    print(f"\n🎯  Chief complaint: {complaint}  (score={score})")

    if complaint:
        tick = auto_tick_chips(sx, complaint, complaints)
        print(f"📋  Auto-tick chips:     {tick['chips_to_tick']}")
        print(f"🚨  Auto-tick red flags: {tick['red_flags_to_tick']}")
        if tick["extras"]:
            print(f"➕  Other symptoms:      {tick['extras']}")

# =========================================================================
# 5. CLI
# =========================================================================
def main():
    p = argparse.ArgumentParser(description="CureBay offline Hindi voice input")
    p.add_argument("--live", action="store_true",
                   help="Record from microphone")
    p.add_argument("--file", help="Transcribe an existing 16kHz mono WAV file")
    p.add_argument("--extract", action="store_true",
                   help="Pipe transcript through symptom extractor")
    p.add_argument("--max-seconds", type=int, default=20)
    args = p.parse_args()

    model = load_model()

    if args.live:
        transcript = transcribe_live(model, max_seconds=args.max_seconds)
    elif args.file:
        transcript = transcribe_file(model, args.file)
    else:
        print("Specify --live or --file")
        sys.exit(1)

    print(f"\n=== TRANSCRIPT ===\n{transcript}\n")

    if args.extract and transcript:
        run_full_pipeline(transcript)


if __name__ == "__main__":
    main()
