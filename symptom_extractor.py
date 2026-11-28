"""
symptom_extractor.py
--------------------
Extracts standardized model symptoms, duration info, and conversational intent
from natural-language user messages without ever inventing unmentioned symptoms.
Supports all 377 binary symptom columns in Final_Augmented_dataset_Diseases_and_Symptoms.csv
as well as legacy 131-symptom schemas.
"""

import re

# Maps canonical model symptom keys -> natural-language phrases/synonyms.
# Every extracted candidate is filtered against the loaded model's actual
# symptom list before being accepted.
SYNONYM_MAP = {
    # --- General / Systemic ---
    "fever": [
        "fever",
        "high fever",
        "mild fever",
        "low fever",
        "low-grade fever",
        "feverish",
        "running a fever",
        "high temperature",
    ],
    "fatigue": [
        "fatigue",
        "fatigued",
        "very tired",
        "really tired",
        "extremely tired",
        "feeling tired",
        "feel tired",
        "tired",
        "exhausted",
        "exhaustion",
        "low energy",
        "no energy",
        "worn out",
    ],
    "weakness": [
        "weakness",
        "feeling weak",
        "feel weak",
        "weak",
    ],
    "chills": [
        "chills",
        "chilly",
        "shivering",
    ],
    "feeling cold": [
        "feeling cold",
        "feel cold",
    ],
    "feeling hot": [
        "feeling hot",
        "feel hot",
        "hot skin",
    ],
    "feeling hot and cold": [
        "feeling hot and cold",
        "hot and cold",
    ],
    "feeling ill": [
        "feeling ill",
        "feel ill",
        "feeling unwell",
        "feel unwell",
        "malaise",
    ],
    "ache all over": [
        "ache all over",
        "body aches",
        "body ache",
        "aching all over",
        "whole body hurts",
    ],
    "sweating": [
        "sweating",
        "night sweats",
        "sweats",
        "sweaty",
    ],
    "dizziness": [
        "dizziness",
        "dizzy",
        "lightheaded",
        "light headed",
        "feeling faint",
        "vertigo",
    ],
    "fainting": [
        "fainting",
        "fainted",
        "passed out",
        "blacked out",
    ],
    "insomnia": [
        "insomnia",
        "cant sleep",
        "can't sleep",
        "trouble sleeping",
        "difficulty sleeping",
        "sleepless",
    ],
    "sleepiness": [
        "sleepiness",
        "sleepy",
        "drowsy",
        "drowsiness",
    ],
    "decreased appetite": [
        "decreased appetite",
        "loss of appetite",
        "lost my appetite",
        "no appetite",
        "not hungry",
    ],
    "excessive appetite": [
        "excessive appetite",
        "excessive hunger",
        "always hungry",
        "very hungry",
    ],
    "recent weight loss": [
        "recent weight loss",
        "weight loss",
        "lost weight",
        "losing weight",
    ],
    "weight gain": [
        "weight gain",
        "gained weight",
        "gaining weight",
    ],
    "thirst": [
        "excessive thirst",
        "very thirsty",
        "always thirsty",
        "thirst",
    ],
    "swollen lymph nodes": [
        "swollen lymph nodes",
        "swelled lymph nodes",
        "swollen glands",
    ],
    "flu-like syndrome": [
        "flu-like syndrome",
        "flu like symptoms",
        "flu-like symptoms",
    ],
    "allergic reaction": [
        "allergic reaction",
    ],

    # --- Head, Neurological & Mental Health ---
    "headache": [
        "headache",
        "headaches",
        "head hurts",
        "head is hurting",
        "head ache",
        "pounding head",
        "aching head",
        "migraine",
    ],
    "frontal headache": [
        "frontal headache",
        "forehead headache",
        "pain in forehead",
    ],
    "anxiety and nervousness": [
        "anxiety and nervousness",
        "anxiety",
        "anxious",
        "nervousness",
        "nervous",
        "panic",
    ],
    "depression": [
        "depression",
        "depressed",
        "feeling down",
    ],
    "restlessness": [
        "restlessness",
        "restless",
    ],
    "disturbance of memory": [
        "disturbance of memory",
        "memory loss",
        "forgetful",
    ],
    "disturbance of smell or taste": [
        "disturbance of smell or taste",
        "loss of smell",
        "lost my smell",
        "cant smell",
        "can't smell",
        "loss of taste",
        "cant taste",
        "can't taste",
    ],
    "slurring words": [
        "slurring words",
        "slurred speech",
    ],
    "seizures": [
        "seizures",
        "seizure",
    ],
    "paresthesia": [
        "paresthesia",
        "numbness and tingling",
        "pins and needles",
        "tingling",
    ],
    "loss of sensation": [
        "loss of sensation",
        "numbness",
        "numb",
    ],
    "focal weakness": [
        "focal weakness",
        "weakness on one side",
    ],

    # --- Respiratory & ENT ---
    "cough": [
        "cough",
        "coughing",
        "dry cough",
        "wet cough",
    ],
    "coughing up sputum": [
        "coughing up sputum",
        "coughing up phlegm",
        "coughing up mucus",
        "phlegm",
        "mucus",
    ],
    "hemoptysis": [
        "hemoptysis",
        "coughing up blood",
        "blood in sputum",
        "bloody sputum",
    ],
    "sore throat": [
        "sore throat",
        "throat hurts",
        "painful throat",
        "scratchy throat",
    ],
    "throat irritation": [
        "throat irritation",
        "itchy throat",
    ],
    "throat swelling": [
        "throat swelling",
        "swollen throat",
    ],
    "throat feels tight": [
        "throat feels tight",
        "tight throat",
    ],
    "swollen or red tonsils": [
        "swollen or red tonsils",
        "swollen tonsils",
        "red tonsils",
    ],
    "difficulty in swallowing": [
        "difficulty in swallowing",
        "hard to swallow",
        "trouble swallowing",
        "painful swallowing",
    ],
    "hoarse voice": [
        "hoarse voice",
        "hoarseness",
        "lost my voice",
    ],
    "nasal congestion": [
        "nasal congestion",
        "stuffy nose",
        "blocked nose",
        "congestion",
        "stuffed up",
    ],
    "coryza": [
        "coryza",
        "runny nose",
        "nose is running",
        "drippy nose",
    ],
    "sneezing": [
        "sneezing",
        "sneezing a lot",
        "sneeze",
    ],
    "sinus congestion": [
        "sinus congestion",
        "blocked sinuses",
    ],
    "painful sinuses": [
        "painful sinuses",
        "sinus pain",
        "sinus pressure",
        "sinuses hurt",
    ],
    "nosebleed": [
        "nosebleed",
        "nose bleed",
        "bleeding nose",
    ],
    "shortness of breath": [
        "shortness of breath",
        "short of breath",
        "breathlessness",
        "out of breath",
    ],
    "difficulty breathing": [
        "difficulty breathing",
        "trouble breathing",
        "hard to breathe",
        "cant breathe",
        "can't breathe",
    ],
    "wheezing": [
        "wheezing",
        "wheeze",
    ],
    "congestion in chest": [
        "congestion in chest",
        "chest congestion",
    ],
    "hurts to breath": [
        "hurts to breath",
        "hurts to breathe",
        "pain when breathing",
    ],
    "ear pain": [
        "ear pain",
        "earache",
        "ear hurts",
    ],
    "ringing in ear": [
        "ringing in ear",
        "ringing in ears",
        "tinnitus",
    ],
    "plugged feeling in ear": [
        "plugged feeling in ear",
        "clogged ear",
        "ear feels blocked",
    ],
    "diminished hearing": [
        "diminished hearing",
        "hearing loss",
        "hard to hear",
        "muffled hearing",
    ],
    "itchy ear(s)": [
        "itchy ears",
        "itchy ear",
    ],

    # --- Eyes ---
    "eye redness": [
        "eye redness",
        "red eyes",
        "red eye",
        "bloodshot eyes",
    ],
    "pain in eye": [
        "pain in eye",
        "eye pain",
        "eyes hurt",
        "eye hurts",
    ],
    "itchiness of eye": [
        "itchiness of eye",
        "itchy eyes",
        "itchy eye",
    ],
    "lacrimation": [
        "lacrimation",
        "watery eyes",
        "teary eyes",
        "eyes watering",
    ],
    "diminished vision": [
        "diminished vision",
        "blurred vision",
        "blurry vision",
        "hard to see clearly",
    ],
    "double vision": [
        "double vision",
        "seeing double",
    ],
    "eyelid swelling": [
        "eyelid swelling",
        "swollen eyelid",
    ],

    # --- Cardiovascular ---
    "sharp chest pain": [
        "sharp chest pain",
        "chest pain",
        "chest hurts",
        "pain in chest",
    ],
    "burning chest pain": [
        "burning chest pain",
    ],
    "chest tightness": [
        "chest tightness",
        "tight chest",
    ],
    "palpitations": [
        "palpitations",
        "heart palpitations",
        "heart fluttering",
        "pounding heart",
    ],
    "increased heart rate": [
        "increased heart rate",
        "fast heart rate",
        "racing heart",
        "heart racing",
        "rapid heartbeat",
    ],
    "decreased heart rate": [
        "decreased heart rate",
        "slow heart rate",
    ],
    "irregular heartbeat": [
        "irregular heartbeat",
        "skipped beats",
    ],

    # --- Gastrointestinal ---
    "sharp abdominal pain": [
        "sharp abdominal pain",
        "stomach pain",
        "stomach ache",
        "stomachache",
        "stomach hurts",
        "pain in my stomach",
        "pain in stomach",
        "abdominal pain",
        "abdomen pain",
        "belly hurts",
        "tummy ache",
    ],
    "burning abdominal pain": [
        "burning abdominal pain",
        "burning stomach pain",
        "stomach burning",
    ],
    "upper abdominal pain": [
        "upper abdominal pain",
        "upper stomach pain",
    ],
    "lower abdominal pain": [
        "lower abdominal pain",
        "lower stomach pain",
    ],
    "stomach bloating": [
        "stomach bloating",
        "bloated stomach",
        "bloating",
        "bloated",
    ],
    "abdominal distention": [
        "abdominal distention",
        "swollen belly",
        "swollen abdomen",
    ],
    "nausea": [
        "nausea",
        "nauseous",
        "queasy",
        "feel like throwing up",
    ],
    "vomiting": [
        "vomiting",
        "vomit",
        "throwing up",
        "threw up",
        "puking",
    ],
    "vomiting blood": [
        "vomiting blood",
        "throwing up blood",
    ],
    "diarrhea": [
        "diarrhea",
        "diarrhoea",
        "loose stools",
        "loose stool",
        "watery stool",
        "runny stomach",
    ],
    "constipation": [
        "constipation",
        "constipated",
        "hard to poop",
        "trouble passing stool",
    ],
    "heartburn": [
        "heartburn",
        "acid reflux",
        "acidity",
        "reflux",
        "sour stomach",
    ],
    "flatulence": [
        "flatulence",
        "excess gas",
        "gassy",
    ],
    "blood in stool": [
        "blood in stool",
        "bloody stool",
        "blood in poop",
    ],
    "rectal bleeding": [
        "rectal bleeding",
    ],
    "jaundice": [
        "jaundice",
        "yellow skin",
        "yellowish skin",
        "yellow eyes",
    ],
    "mouth ulcer": [
        "mouth ulcer",
        "mouth ulcers",
        "canker sore",
        "canker sores",
    ],
    "mouth dryness": [
        "mouth dryness",
        "dry mouth",
    ],
    "toothache": [
        "toothache",
        "tooth ache",
        "tooth hurts",
    ],

    # --- Urinary ---
    "painful urination": [
        "painful urination",
        "burning urination",
        "burns when i pee",
        "hurts to pee",
        "burning when urinating",
    ],
    "frequent urination": [
        "frequent urination",
        "peeing a lot",
        "urinating a lot",
    ],
    "blood in urine": [
        "blood in urine",
        "blood in pee",
    ],
    "retention of urine": [
        "retention of urine",
        "cant pee",
        "can't pee",
        "trouble urinating",
    ],

    # --- Musculoskeletal ---
    "back pain": [
        "back pain",
        "backache",
        "back hurts",
    ],
    "low back pain": [
        "low back pain",
        "lower back pain",
        "lower back hurts",
    ],
    "neck pain": [
        "neck pain",
        "neck hurts",
        "sore neck",
    ],
    "neck stiffness or tightness": [
        "neck stiffness or tightness",
        "stiff neck",
        "neck stiffness",
    ],
    "joint pain": [
        "joint pain",
        "joints hurt",
        "aching joints",
        "painful joints",
    ],
    "joint swelling": [
        "joint swelling",
        "swollen joints",
    ],
    "muscle pain": [
        "muscle pain",
        "muscle aches",
        "muscle ache",
        "sore muscles",
        "muscles hurt",
    ],
    "muscle weakness": [
        "muscle weakness",
        "weak muscles",
    ],
    "cramps and spasms": [
        "cramps and spasms",
        "muscle cramps",
        "cramps",
        "cramping",
    ],
    "knee pain": [
        "knee pain",
        "knee hurts",
        "knees hurt",
    ],
    "knee swelling": [
        "knee swelling",
        "swollen knee",
    ],
    "shoulder pain": [
        "shoulder pain",
        "shoulder hurts",
    ],
    "hip pain": [
        "hip pain",
        "hip hurts",
    ],
    "arm pain": [
        "arm pain",
        "arm hurts",
    ],
    "leg pain": [
        "leg pain",
        "leg hurts",
        "legs hurt",
    ],
    "leg swelling": [
        "leg swelling",
        "swollen legs",
        "swollen leg",
    ],
    "ankle swelling": [
        "ankle swelling",
        "swollen ankles",
        "swollen ankle",
    ],
    "ankle pain": [
        "ankle pain",
        "ankle hurts",
    ],
    "foot or toe pain": [
        "foot or toe pain",
        "foot pain",
        "toe pain",
        "feet hurt",
    ],
    "hand or finger pain": [
        "hand or finger pain",
        "hand pain",
        "finger pain",
        "hand hurts",
    ],
    "wrist pain": [
        "wrist pain",
        "wrist hurts",
    ],

    # --- Skin ---
    "skin rash": [
        "skin rash",
        "rash",
        "rashes",
        "hives",
    ],
    "itching of skin": [
        "itching of skin",
        "itchy skin",
        "skin itches",
        "itching",
        "itchy",
        "itchiness",
        "itch",
    ],
    "skin swelling": [
        "skin swelling",
        "swollen skin",
    ],
    "acne or pimples": [
        "acne or pimples",
        "acne",
        "pimples",
        "pimple",
    ],
    "skin dryness, peeling, scaliness, or roughness": [
        "skin dryness, peeling, scaliness, or roughness",
        "dry skin",
        "peeling skin",
        "flaky skin",
        "scaly skin",
    ],
    "blister": [
        "blister",
        "blisters",
    ],
    "bruising": [
        "bruising",
        "bruise easily",
        "bruises",
    ],
    "itchy scalp": [
        "itchy scalp",
        "scalp itches",
    ],
    "dry or flaky scalp": [
        "dry or flaky scalp",
        "dandruff",
        "flaky scalp",
    ],

    # --- Legacy 131-feature compatibility aliases (ignored if absent from model) ---
    "high_fever": ["high fever", "fever", "feverish"],
    "mild_fever": ["mild fever", "low fever", "slight fever"],
    "stomach_pain": ["stomach pain", "stomach ache", "stomachache", "stomach hurts"],
    "throat_irritation": ["sore throat", "throat irritation", "throat hurts"],
    "itching": ["itching", "itchy", "itch"],
    "diarrhoea": ["diarrhea", "diarrhoea"],
    "breathlessness": ["shortness of breath", "breathlessness"],
}

NEGATION_REGEX = re.compile(
    r"(?:\bno\b|\bnot\b|\bwithout\b|\bnever\b|\bnone\b|\bdenies\b|"
    r"\bdon'?t\s+have\b|\bdo\s+not\s+have\b|\bhaven'?t\s+had\b|\bno\s+sign\s+of\b)\s*$",
    re.IGNORECASE,
)

DURATION_REGEX = re.compile(
    r"\b("
    r"since\s+(?:yesterday|last\s+night|this\s+morning|last\s+week|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"\d+\s+(?:hour|hours|day|days|week|weeks|month|months)\s+ago)|"
    r"(?:for\s+)?(?:the\s+past\s+)?\d+\s+(?:hour|hours|day|days|week|weeks|month|months)|"
    r"(?:for\s+)?(?:a\s+few|several|couple\s+of)\s+(?:hours|days|weeks)|"
    r"yesterday|last\s+night|this\s+morning|all\s+day|today|recently|a\s+week|two\s+days|three\s+days"
    r")\b",
    re.IGNORECASE,
)

NO_MORE_SYMPTOMS_REGEX = re.compile(
    r"\b(no|none|nothing\s+else|that'?s\s+all|just\s+that|no\s+other|nope|not\s+really)\b",
    re.IGNORECASE,
)

# Contextual follow-up suggestions drawn from common dataset symptoms
RELATED_FOLLOWUPS = {
    "sharp abdominal pain": ["nausea", "vomiting", "diarrhea", "heartburn"],
    "stomach_pain": ["nausea", "vomiting", "acidity"],
    "headache": ["fever", "nausea", "dizziness", "neck pain"],
    "cough": ["fever", "sore throat", "nasal congestion", "shortness of breath"],
    "fatigue": ["fever", "weakness", "dizziness", "headache"],
    "fever": ["cough", "chills", "headache", "fatigue"],
    "skin rash": ["itching", "fever", "skin swelling"],
    "itching of skin": ["skin rash", "skin dryness", "skin swelling"],
}


def _build_candidate_phrases(valid_symptoms):
    """
    Build a sorted list of (phrase, symptom_key) pairs restricted to the
    exact symptom keys supported by the loaded model.
    Longer phrases are matched before shorter ones.
    """
    pairs = []
    for sym_key in valid_symptoms:
        readable = sym_key.strip()
        if readable.endswith(".1"):
            readable = readable[:-2]
        readable = readable.replace("_", " ")
        readable = re.sub(r"\s+", " ", readable).lower()

        phrases = set(SYNONYM_MAP.get(sym_key, []))
        phrases.add(readable)
        for p in phrases:
            pairs.append((p.lower(), sym_key))

    # Sort longest phrase first so specific phrases win over substrings
    pairs.sort(key=lambda item: (-len(item[0]), item[1]))
    return pairs


def _is_negated(text, match_start):
    """Check only the local clause before match_start for negation words."""
    window_start = max(0, match_start - 35)
    prefix = text[window_start:match_start]
    clause = re.split(r"[.,;!?\n]|\bbut\b|\band\b|\bexcept\b", prefix)[-1]
    return bool(NEGATION_REGEX.search(clause))


def extract_symptoms(text, valid_symptoms):
    """
    Extract standardized model symptom keys mentioned in `text`.
    Only returns symptoms present in `valid_symptoms` and explicitly mentioned
    (not negated) in the user's message.
    """
    if not text or not text.strip():
        return []

    lowered = text.lower()
    candidates = _build_candidate_phrases(valid_symptoms)
    occupied_spans = []
    found = []
    found_set = set()

    for phrase, sym_key in candidates:
        pattern = re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)")
        for match in pattern.finditer(lowered):
            start, end = match.span()
            if any(not (end <= s or start >= e) for s, e in occupied_spans):
                continue
            if _is_negated(lowered, start):
                continue

            occupied_spans.append((start, end))
            if sym_key not in found_set:
                found_set.add(sym_key)
                found.append(sym_key)

    return found


def extract_duration(text):
    """Extract duration phrase (e.g., 'since yesterday', 'for 3 days') if present."""
    if not text:
        return None
    match = DURATION_REGEX.search(text)
    if match:
        return match.group(1).strip()
    return None


def indicates_no_more_symptoms(text):
    """Return True if the user indicates they have no additional symptoms to add."""
    if not text:
        return False
    return bool(NO_MORE_SYMPTOMS_REGEX.search(text.strip()))


def suggest_related_symptoms(current_symptoms):
    """Return a short list of readable related symptoms for natural follow-up prompts."""
    for sym in current_symptoms:
        if sym in RELATED_FOLLOWUPS:
            return RELATED_FOLLOWUPS[sym][:3]
    return ["fever", "headache", "nausea"]
