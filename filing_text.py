"""Extract a business passage in document order and mask issuer identifiers."""

import re
import unicodedata

from lxml import html

BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "section", "page"}
SKIP = {"head", "script", "style", "ix:hidden", "ix:header", "noscript"}
SUFFIX = {
    "incorporated",
    "inc",
    "corporation",
    "corp",
    "company",
    "co",
    "plc",
    "ltd",
    "limited",
    "holdings",
    "holding",
    "group",
    "llc",
    "lp",
    "sa",
    "nv",
    "ag",
    "the",
    "new",
}
GENERIC = SUFFIX | {
    "american",
    "first",
    "international",
    "united",
    "global",
    "bank",
    "general",
    "capital",
    "national",
    "services",
    "energy",
    "financial",
    "applied",
    "health",
    "the",
    "of",
    "and",
    "technology",
    "technologies",
    "partners",
    "life",
    "medical",
}
LEGAL = re.compile(
    r"forward.looking statements?|undue reliance|incorporat(?:ed|ion) by reference|"
    r"read (?:this|the) (?:entire|following|prospectus)|table of contents|"
    r"risks? (?:described|discussed|set forth)|in this prospectus,? (?:the )?(?:terms?|references)|"
    r"summary highlights|item 1a\W+risk factors|commission file number|registrant.*check mark|"
    r"additional information.*prospectus|section 27a of|private securities litigation reform act",
    re.IGNORECASE,
)


def clean(text):
    text = unicodedata.normalize("NFKC", text).replace("\xad", "")
    return re.sub(r"\s+", " ", text).strip()


def paragraphs(raw):
    root = html.fromstring(raw, parser=html.HTMLParser(encoding="utf-8", recover=True))
    pieces = []

    def visit(e):
        if not isinstance(e.tag, str):
            return
        tag = e.tag.lower()
        if tag in SKIP or re.search(
            r"display\s*:\s*none", e.get("style", ""), re.IGNORECASE
        ):
            return
        if tag in BLOCK:
            pieces.append("\n")
        if e.text:
            pieces.append(e.text)
        for child in e:
            visit(child)
            if child.tail:
                pieces.append(child.tail)
        if tag in BLOCK:
            pieces.append("\n")
        elif tag in {"td", "th"}:
            pieces.append(" ")

    visit(root)
    lines = [p for line in "".join(pieces).splitlines() if (p := clean(line))]
    joined = []
    for line in lines:
        if joined:
            last = joined[-1]
            wraps = (
                len(last.split()) >= 6
                and last[-1] not in ".!?;:"
                and not last.isupper()
                and not line.isupper()
                and (
                    line[0].islower() or (len(line.split()) >= 5 and not line.istitle())
                )
            )
            if wraps:
                joined[-1] = last + " " + line
                continue
        joined.append(line)
    return joined


def business_passage(raw, annual):
    lines = paragraphs(raw)
    choices = []
    for i, text in enumerate(lines):
        heading = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
        heading = clean(heading)
        if (
            not text
            or text[0].islower()
            or (heading == "business" and text[-1] in ".,;")
        ):
            continue
        if len(heading) > 95:
            continue
        if re.fullmatch(
            r"(?:item 1\s*)?business(?: overview| description| summary)?|our business|description of (?:our |the )?business",
            heading,
        ):
            priority = 5
        elif re.fullmatch(
            r"item 4 information on the company|b business overview|our company|company overview",
            heading,
        ):
            priority = 4
        elif heading == "overview":
            priority = 3
        elif not annual and heading in {
            "prospectus summary",
            "our mission",
            "who we are",
        }:
            priority = 4
        elif not annual and heading == "summary":
            priority = 2
        else:
            continue
        nearby = lines[i + 1 : i + 15]
        if not any(
            len(line.split()) >= 18 and not LEGAL.search(line) for line in nearby[:7]
        ):
            continue
        choices.append((priority, i, text))
    for _, index, heading in sorted(choices, key=lambda hit: (-hit[0], hit[1])):
        selected, count = [], 0
        for line in lines[index + 1 : index + 100]:
            if re.fullmatch(
                r"(?:item 1a\W*)?risk factors|management.s discussion and analysis.*|"
                r"the offering|use of proceeds|dividend policy|legal proceedings",
                line,
                re.IGNORECASE,
            ):
                break
            words = line.split()
            if (
                len(words) < 12
                or LEGAL.search(line)
                or sum(ch.isdigit() for ch in line) / len(line) > 0.13
            ):
                continue
            selected.append(line)
            count += len(words)
            if count >= 1050:
                break
        if count >= 70:
            return heading, " ".join(" ".join(selected).split()[:1050])
    return "", ""


def identifier_word(word):
    # Filed names sometimes omit punctuation that appears in the prospectus,
    # for example an apostrophe before the final s or a hyphen inside a brand.
    return r"['’ʼ.‐‑–-]?".join(re.escape(letter) for letter in word)


def name_patterns(names, ticker):
    aliases = {ticker} if isinstance(ticker, str) and ticker.strip() else set()
    for name in names:
        if not name:
            continue
        tokens = re.findall(r"[^\W_]+", clean(name).casefold())
        if not tokens:
            continue
        aliases.add(" ".join(tokens))
        while len(tokens) > 1 and tokens[-1] in SUFFIX:
            tokens.pop()
        if tokens[0] == "the" and len(tokens) > 1:
            tokens = tokens[1:]
        aliases.add(" ".join(tokens))
        if len(tokens) > 1 and tokens[0] not in GENERIC and len(tokens[0]) >= 3:
            for end in range(1, len(tokens)):
                aliases.add(" ".join(tokens[:end]))
    patterns = []
    for alias in sorted(aliases, key=lambda s: (-len(s), s)):
        parts = re.findall(r"[^\W_]+", alias)
        if parts:
            patterns.append(
                r"(?<!\w)" + r"[\W_]*".join(map(identifier_word, parts)) + r"(?!\w)"
            )
    return patterns


def declared_aliases(text, names):
    normalized = text.translate(str.maketrans({"“": '"', "”": '"'}))
    skip = {
        "we",
        "our",
        "us",
        "the company",
        "company",
        "the registrant",
        "registrant",
        "our company",
        "the group",
        "group",
        "our business",
        "parent",
    }
    aliases = set()
    for name in names:
        tokens = re.findall(r"[^\W_]+", clean(name))
        if not tokens:
            continue
        legal = r"[\W_]*".join(map(identifier_word, tokens))
        pattern = r"(?<!\w)" + legal + r"(?!\w)[\s.,]*\(([^()]{1,240})\)"
        for match in re.finditer(pattern, normalized, re.IGNORECASE):
            body = match[1]
            if not re.search(
                r"\b(?:we|our|us|company|referred|registrant)\b", body, re.IGNORECASE
            ):
                continue
            candidates = re.findall(r'"([^"]{1,48})"', body)
            for candidate in candidates:
                candidate = candidate.strip(" ,.;:”")
                if (
                    candidate.casefold() not in skip
                    and candidate[:1].isupper()
                    and len(candidate.split()) <= 5
                    and len(candidate) >= 2
                ):
                    aliases.add(candidate)
    return sorted(aliases)


def redact(text, names, ticker):
    aliases = declared_aliases(text, names)
    patterns = name_patterns([*names, *aliases], ticker)
    pattern = re.compile("|".join(patterns), re.IGNORECASE)
    masked = pattern.sub("[issuer]", text)
    if pattern.search(masked.replace("[issuer]", " ")):
        raise ValueError("unmasked issuer identifier")
    return masked, aliases


def mask(text, names, ticker):
    return redact(text, names, ticker)[0]
