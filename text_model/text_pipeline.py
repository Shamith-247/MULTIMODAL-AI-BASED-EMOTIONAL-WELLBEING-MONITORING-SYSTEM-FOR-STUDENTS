#!/usr/bin/env python3
"""
SignalWell — Text Model Standalone Python Pipeline
===================================================
Evaluates complex text narratives using the production SignalWell
Context-Aware Transformer + Situational Discourse Analyzer.
"""

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SIGNALWELL_DIR = os.path.join(PROJECT_ROOT, "SignalWell")
if SIGNALWELL_DIR not in sys.path:
    sys.path.insert(0, SIGNALWELL_DIR)

from text_analyzer import TextEmotionAnalyzer  # noqa: E402


def analyze_text(text: str):
    analyzer = TextEmotionAnalyzer()
    return analyzer.analyze(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignalWell Text Pipeline")
    parser.add_argument("--text", type=str, required=True, help="Input narrative")
    args = parser.parse_args()

    res = analyze_text(args.text)
    eng = res.get("engine_info", {})
    print("\n" + "=" * 72)
    print(" SIGNALWELL CONTEXT-AWARE TEXT EMOTION INFERENCE")
    print("=" * 72)
    print(f"Engine:          {eng.get('name')} [{eng.get('backend')}]")
    print(f"Text:            \"{res['text']}\"")
    print(f"Primary Emotion: {res['top_emotion']} ({res['confidence_pct']}% model prob)")
    if res.get("secondary_emotions"):
        sec = ", ".join(f"{s['emotion']} ({s['probability_pct']}%)" for s in res["secondary_emotions"])
        print(f"Secondary:       {sec}")
    print(f"Summary:         {res.get('contextual_summary')}")
    attr = res.get("emotion_attribution", {})
    if attr.get("other_party_emotions"):
        print(f"Other Party:     {attr['other_party_emotions']}")
    prog = res.get("emotional_progression", {})
    if prog.get("has_progression"):
        print(
            f"Progression:     {prog['starting_context']['emotion']} --({prog['turning_point']})--> {prog['current_context']['emotion']}"
        )
    print("=" * 72)
