# prescription_parser.py
import re

COMMON_MEDICINES = [
    "paracetamol", "pcm", "crocin", "dolo", "aspirin", "ibuprofen",
    "amoxicillin", "metformin", "azithromycin", "omeprazole", "pantoprazole",
    "cetirizine", "levocetirizine", "dexamethasone", "prednisolone",
    "insulin", "atorvastatin", "metoprolol"
]

def clean_text(t):
    t = t.lower()
    t = re.sub(r"[^a-z0-9\n ]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t

def parse_medicines(text):
    text = clean_text(text)
    words = text.split()

    found = []
    for med in COMMON_MEDICINES:
        if med in text:
            found.append(med)

    # pattern for medicine-like words (Brand names)
    med_pattern = r"\b[a-z]{4,15}[0-9]*\b"
    for w in re.findall(med_pattern, text):
        if len(w) > 4 and w not in found:
            found.append(w)

    return list(set(found))
