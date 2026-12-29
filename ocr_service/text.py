"""Clean-up of recognised text and simple language detection."""
import re
import unicodedata

TO_FA = str.maketrans("يىك٠١٢٣٤٥٦٧٨٩", "ییک۰۱۲۳۴۵۶۷۸۹")
TO_AR = str.maketrans("یک۰۱۲۳۴۵۶۷۸۹", "يك٠١٢٣٤٥٦٧٨٩")
FA_WORDS = set("را که از در با به این آن است برای می های یک تا هم هر شد شود کرد کنید شما ما بود نیست دارد باید لطفا روی بر خود چه".split())
AR_WORDS = set("في من على إلى الى التي الذي هذا هذه كان لا ما عن مع أن إن هو هي قال بعد كل ذلك بين قد لم أو او".split())
EN_WORDS = set("the of and to in is you that it for on are with as this have from or by not what we can your will a i be at my please call before new our can was were has had they he she his her if an so do now more all about says say".split())


def is_arabic(c):
    return "\u0600" <= c <= "\u06ff" or "\ufb50" <= c <= "\ufdff" or "\ufe70" <= c <= "\ufeff"


def script(text):
    ar = sum(is_arabic(c) and c.isalpha() for c in text)
    la = sum(c.isalpha() and c < "\u0250" for c in text)
    if not ar and not la:
        return "Arab" if any(c in "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩" for c in text) else "Zyyy"
    return "Arab" if ar >= la else "Latn"


def arabic_votes(text):
    """Positive for Persian, negative for Arabic."""
    words = re.findall(r"[^\W\d_]+", text)
    fa = 2 * len(re.findall("[پچژگ]", text)) + 2 * sum(w.translate(TO_FA) in {x.translate(TO_FA) for x in FA_WORDS} for w in words)
    ar = 2 * len(re.findall("[ةأإؤ]", text)) + 2 * sum(w.translate(TO_AR) in {x.translate(TO_AR) for x in AR_WORDS} for w in words)
    return fa - ar - sum(w.startswith("ال") and len(w) > 3 for w in words)


def language(text):
    s = script(text)
    if s == "Arab":
        v = arabic_votes(text)
        return "fa" if v >= 2 else "ar" if v <= -2 else "und"
    if s == "Latn" and EN_WORDS & set(re.findall(r"[a-z]+", text.lower())):
        return "en"
    return "und"


def clean(text, arabic=False):
    """Standard letters: Persian ones unless the page is Arabic."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(unicodedata.normalize("NFKC", c) if "\ufb50" <= c <= "\ufeff" else c for c in text)
    if arabic:
        text = text.translate(TO_AR)
    elif script(text) == "Arab":
        text = text.translate(TO_FA)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r" ([،؛؟.,!:])(?= |$)", r"\1", text)
