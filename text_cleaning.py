
import re

FILLER_WORDS = {
    "hello", "hi", "kindly", "sir", "madam", "please", "pls", "plz", "thank", "thanks",
    "you", "asap", "urgent", "help", "resolve", "check", "since", "ago", "days", "day",
    "the", "a", "an", "is", "are", "am", "in", "at", "on", "of", "to", "for", "my", "our",
    "me", "i", "we", "it", "this", "that", "with", "from", "and", "but", "still",
    "hai", "hain", "ho", "ka", "ki", "ke", "ko", "se", "me", "mein", "mera", "meri",
    "kya", "bahut", "abhi", "tak", "ye", "yeh", "kripya", "ji",
    "thakurli", "dombivli", "flat",
}

HINGLISH_MAP = {
    "bijli": "light", "batti": "light", "current": "light", "power": "light",
    "electricity": "light", "supply": "light",
    "gayi": "gone", "chali": "gone", "gaya": "gone", "band": "gone",
    "aaya": "came", "aayi": "came", "aaye": "came", "aayega": "come",
    "bil": "bill", "mitar": "meter", "metar": "meter",
    "kharab": "fault", "jal": "burnt", "toota": "broken", "tuta": "broken",
    "naya": "new", "nayi": "new", "naye": "new",
    "ghante": "hours", "ghanta": "hours",
    "zyada": "high", "jyada": "high",
    "cuts": "cut",
}

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)       # remove digits, punctuation, symbols
    tokens = [t for t in text.split() if t not in FILLER_WORDS]
    tokens = [HINGLISH_MAP.get(t, t) for t in tokens]
    return " ".join(tokens)
if __name__ == "__main__":

    text = "Mera electricity bill bahut zyada hai"

    result = clean_text(text)

    print("Original Text:", text)
    print("Cleaned Text:", result)