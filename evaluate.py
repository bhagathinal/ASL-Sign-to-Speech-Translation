# evaluate.py
import json
import os
from postprocess import LMCorrector
from difflib import SequenceMatcher

lm = LMCorrector()

def levenshtein(a, b):
    n = len(a); m = len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0]=i
    for j in range(m+1): dp[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):
            cost = 0 if a[i-1]==b[j-1] else 1
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
    return dp[n][m]

def compute_accuracy(sessions):
    results = []
    for s in sessions:
        preds = [p['char'] for p in s['pred_sequence'] if p and p.get('char') is not None] if isinstance(s['pred_sequence'][0], dict) else [c for c in s['pred_sequence'] if c]
        # depending on how saved, adapt
        try:
            raw = "".join([p['char'] for p in s['pred_sequence'] if p['char'] is not None])
        except Exception:
            raw = "".join([p for p in s['pred_sequence'] if p is not None])
        raw = raw.strip()
        gt = s['gt'].strip()

        corrected = lm.correct(raw)

        lev_raw = levenshtein(raw, gt)
        letter_acc = 1.0 - (lev_raw / max(1, len(gt)))

        sm = SequenceMatcher(None, corrected, gt)
        word_sim = sm.ratio()

        results.append({
            "raw": raw,
            "corrected": corrected,
            "gt": gt,
            "letter_acc": letter_acc,
            "word_sim": word_sim
        })
    return results

if __name__ == "__main__":
    if not os.path.exists("sessions.json"):
        print("sessions.json not found. Export sessions from the running server first (/export_sessions).")
        exit(1)
    with open("sessions.json", "r") as f:
        sessions = json.load(f)
    res = compute_accuracy(sessions)
    if not res:
        print("No sessions to evaluate.")
        exit(0)
    avg_letter_acc = sum(r['letter_acc'] for r in res) / len(res)
    avg_word_sim = sum(r['word_sim'] for r in res) / len(res)
    print(f"Samples: {len(res)}")
    print(f"Avg letter accuracy (raw): {avg_letter_acc:.3f}")
    print(f"Avg word similarity (corrected vs gt): {avg_word_sim:.3f}")
    with open("evaluation_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print("Saved evaluation_results.json")
