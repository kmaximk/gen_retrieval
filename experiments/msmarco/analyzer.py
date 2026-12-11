import re
from collections.abc import Callable

LEGACY_WORD = re.compile(r"\b\w+\b")
STOP_WORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)
POSSESSIVES = ("'s", "’s", "＇s")
MAX_TOKEN_LENGTH = 255


def simple_words(text: str) -> list[str]:
    return LEGACY_WORD.findall(text.lower())


def make_analyzer(name: str) -> Callable[[str], list[str]]:
    if name == "regex":
        return simple_words

    def without_stop_words(text: str) -> list[str]:
        return [word for word in simple_words(text) if word not in STOP_WORDS]

    if name == "stopwords":
        return without_stop_words
    if name not in ("porter", "english"):
        raise ValueError(f"Unknown analyzer: {name}")

    from Stemmer import Stemmer

    stem = Stemmer("porter").stemWords
    if name == "porter":
        return lambda text: stem(without_stop_words(text))

    import regex

    segments = regex.compile(
        r"(?:\p{lb=SA}[\p{wb=Extend}\p{wb=Format}\p{wb=ZWJ}]*)+|\b.+?\b",
        regex.WORD | regex.DOTALL,
    )
    content = regex.compile(
        r"[\p{wb=ALetter}\p{wb=Numeric}\p{wb=Hebrew_Letter}\p{wb=Katakana}"
        r"\p{sc=Han}\p{sc=Hiragana}\p{lb=SA}"
        r"\p{Extended_Pictographic}\p{Regional_Indicator}\u20e3]"
    )

    def analyze(text: str) -> list[str]:
        words = []
        for token in segments.findall(text):
            if not ((token.isascii() and token.isalnum()) or content.search(token)):
                continue
            for offset in range(0, len(token), MAX_TOKEN_LENGTH):
                word = token[offset : offset + MAX_TOKEN_LENGTH]
                if not word.isascii():
                    word = word.replace("İ", "i").replace("Σ", "σ")
                word = word.lower()
                if word.endswith(POSSESSIVES):
                    word = word[:-2]
                if word and word not in STOP_WORDS:
                    words.append(word)
        return stem(words)

    return analyze
