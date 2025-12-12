# postprocess.py
import time
from collections import deque, Counter

# Try to import transformers; if not present we'll fall back to spellchecker
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

try:
    from spellchecker import SpellChecker
    SPELLCHECKER_AVAILABLE = True
except Exception:
    SPELLCHECKER_AVAILABLE = False

class TemporalSmoother:
    """
    Keep last N predictions and perform majority voting. Also helps avoid
    repeated characters when sign is held.
    """
    def __init__(self, maxlen=6):
        self.buf = deque(maxlen=maxlen)
        self.last_output = None
        self.last_emit_time = 0

    def add(self, pred):
        self.buf.append(pred)

    def majority(self):
        if not self.buf:
            return None
        c = Counter(self.buf)
        if None in c:
            del c[None]
        if not c:
            return None
        return c.most_common(1)[0][0]

    def emit(self, hold_threshold=0.6):
        """
        Emit only when majority is stable. hold_threshold: fraction
        of buffer that must be the same to emit.
        """
        if not self.buf:
            return None
        c = Counter(self.buf)
        if None in c:
            del c[None]
        if not c:
            return None
        top, cnt = c.most_common(1)[0]
        if cnt / len(self.buf) >= hold_threshold:
            t = time.time()
            # avoid duplicates in short succession
            if self.last_output == top and (t - self.last_emit_time) < 0.8:
                return None
            self.last_output = top
            self.last_emit_time = t
            return top
        return None

class LMCorrector:
    """
    Provides sequence correction using T5-small if available,
    otherwise falls back to pyspellchecker.
    """
    def __init__(self):
        self.use_transformers = False
        self.spell = None
        self.t5 = None
        if TRANSFORMERS_AVAILABLE:
            try:
                # Use default device (CPU). If GPU available and configured, transformers will use it.
                self.t5 = pipeline("text2text-generation", model="t5-small")
                self.use_transformers = True
            except Exception:
                self.t5 = None
                self.use_transformers = False

        if SPELLCHECKER_AVAILABLE:
            try:
                self.spell = SpellChecker()
            except Exception:
                self.spell = None

    def correct(self, raw_letters):
        """
        raw_letters: a string like 'HELLO WORLD' or 'H E L L O  W O R L D'
        We will join to words, keep capitals, and correct spelling/spacing.
        """
        if not raw_letters:
            return ""

        s = raw_letters.strip()
        # collapse repeated spaces
        while "  " in s:
            s = s.replace("  ", " ")
        sentence = s.strip()

        if self.use_transformers and self.t5:
            try:
                prompt = f"fix: {sentence}"
                out = self.t5(prompt, max_length=128)
                corrected = out[0]["generated_text"]
                return corrected
            except Exception:
                pass

        # fallback: simple word-by-word spellchecker
        if self.spell:
            words = sentence.split()
            corrected_words = []
            for w in words:
                # if it's a single letter like 'A' keep as is
                if len(w) == 1 and w.isalpha():
                    corrected_words.append(w)
                else:
                    try:
                        cw = self.spell.correction(w)
                        if cw is None:
                            cw = w
                    except Exception:
                        cw = w
                    corrected_words.append(cw)
            return " ".join(corrected_words)

        return sentence
