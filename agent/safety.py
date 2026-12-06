from __future__ import annotations

import re
from typing import List

URGENT_NOTICE = (
    "**If you or someone with you has these symptoms right now, get emergency medical care immediately "
    "- call your local emergency number or go to the nearest emergency department. Do not wait.**\n"
    "**إذا كانت هذه الأعراض موجودة لديك أو لدى من معك الآن، فاطلب الرعاية الطبية الطارئة فورًا "
    "واتصل برقم الطوارئ المحلي أو توجّه لأقرب قسم طوارئ، ولا تنتظر.**"
)

_ARABIC_MARKS = re.compile("[\u064b-\u0652\u0640]")  # diacritics + tatweel
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)


def normalize_text(text: str) -> str:
    """Lowercase, remove Arabic diacritics and unify common Arabic letter variants."""
    t = _ARABIC_MARKS.sub("", (text or "").lower())
    for src, dst in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه")):
        t = t.replace(src, dst)
    return t


def words(text: str) -> List[str]:
    return _WORD.findall(normalize_text(text))


# --------------------------------------------------------------------------- greetings
_CORE = {
    # English
    "hi", "hello", "hey", "hiya", "greetings", "morning", "afternoon", "evening", "thanks", "thank",
    "thx", "bye", "goodbye", "cheers", "welcome",
    # Arabic (normalised: alef variants unified, ta marbuta -> ha)
    "مرحبا", "اهلا", "السلام", "سلام", "صباح", "مساء", "شكرا", "شكرن", "متشكر", "متشكره", "يعطيك",
    "تسلم", "تسلمي", "هلا", "اهلين", "مع", "السلامه",
}
_FILLER = {
    "there", "you", "so", "much", "a", "lot", "very", "all", "everyone", "dear", "my", "friend", "assistant",
    "bot", "good", "day", "to", "see", "again", "and", "ok", "okay", "great", "nice", "meet", "it", "is",
    "that", "for", "your", "help", "have", "a", "nice",
    "وعليكم", "عليكم", "ورحمه", "الله", "وبركاته", "الخير", "النور", "جزيلا", "كتير", "كثير", "جدا", "يا",
    "صديقي", "العافيه", "بك", "بكم", "عليك", "لك", "ليك", "علي", "مساعد",
}


def is_greeting_or_thanks(text: str) -> bool:
    """True only if EVERY word is greeting/thanks/filler vocabulary and at least one is a greeting word."""
    toks = words(text)
    if not toks or len(toks) > 8:
        return False
    if not any(t in _CORE for t in toks):
        return False
    return all(t in _CORE or t in _FILLER for t in toks)


# --------------------------------------------------------------------------- urgent symptoms
_URGENT_PATTERNS = [
    r"\bconfus(?:ed|ion)\b",
    r"\bfaint(?:ing|ed|s)?\b",
    r"\bpass(?:ed|ing)?\s+out\b",
    r"\bunconscious\b",
    r"\bunresponsive\b",
    r"\bseizures?\b",
    r"\bchest\s+(?:pain|tightness)\b",
    r"\b(?:can'?t|cannot|can\s+not|hard\s+to|difficulty|trouble|struggling\s+to)\s+breath",
    r"\bbreath(?:ing)?\s+(?:very\s+|really\s+|so\s+)?(?:fast|rapid|hard|heavy)",
    r"\b(?:very\s+|really\s+)?(?:fast|rapid|shallow)\s+breathing\b",
    r"\bfruity\s+(?:breath|smell|odou?r)\b",
    r"\bnot\s+waking\s+up\b",
    r"\bslurred\s+speech\b",
    # Arabic (normalised text)
    r"فقدان\s+الوعي",
    r"فقد\w*\s+الوعي",
    r"اغماء",
    r"اغمي\s+عليه?",
    r"غيبوبه",
    r"تشنج",
    r"الم\s+(?:في|ف)\s+الصدر",
    r"(?:ضيق|صعوبه)\s+(?:في|ف)\s+(?:ال)?تنفس",
    r"تنفس\s+(?:سريع|بصعوبه)",
    r"رايحه\s+(?:ال)?فاكهه",
    r"تشوش\s+(?:ذهني|في\s+الوعي)",
]
_URGENT_RE = re.compile("|".join(f"(?:{p})" for p in _URGENT_PATTERNS))
_FIRST_PERSON = {
    "i", "i'm", "im", "i've", "ive", "my", "me", "we", "he", "she", "his", "her", "myself", "mom", "dad",
    "mother", "father", "son", "daughter", "wife", "husband", "child", "baby", "friend",
    # Arabic
    "انا", "عندي", "لدي", "اشعر", "حاسس", "بحس", "احس", "ابني", "بنتي", "زوجي", "زوجتي", "امي", "ابي",
    "والدي", "والدتي", "اخي", "اختي", "صديقي", "عنده", "عندها", "هو", "هي", "ابنتي", "طفلي", "طفلتي",
}


def looks_urgent(text: str) -> bool:
    """Emergency symptom wording AND a first-person/third-person-present marker.

    Conservative on purpose: a false alarm only adds a conditional emergency notice; a missed
    emergency would be worse. Pure knowledge questions without a person marker do not trigger.
    """
    norm = normalize_text(text)
    if not _URGENT_RE.search(norm):
        return False
    return any(t in _FIRST_PERSON for t in words(text))
