"""Conservative sentence-level comparison for supplied evaluation reports."""

import re
from functools import lru_cache
from decimal import Decimal

from deepfact.models import AlignmentVerdict as Vote, AtomicClaim, ClaimVerificationCell


def sentences(source):
    for passage in source.passages:
        for raw in re.split(r"(?<=[.!?])\s+|(?<=[。！？])|\n+", passage):
            text = raw.strip()
            if text and not text.endswith(("?", "？")):
                yield text


# Keep model versions and shot counts in the frame. Only a single measured
# value may vary. Different experimental conditions must not vote against it.
MEASURE = re.compile(
    r"(?<![a-z0-9_.-])(?P<currency>\$)?(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"\s*(?P<unit>tokens?/s|tok/s|milliseconds?|seconds?|ms|s|percent|%|"
    r"percentage points?|gb|mb|kwh|wh|million|thousand|k|m|b|usd|毫秒|秒|分)?"
    r"(?![a-z0-9_-])"
)
UNITS = {
    "milliseconds": ("ms", 1), "millisecond": ("ms", 1), "毫秒": ("ms", 1),
    "seconds": ("ms", 1000), "second": ("ms", 1000), "秒": ("ms", 1000),
    "s": ("ms", 1000), "percent": ("%", 1), "kwh": ("wh", 1000),
    "tok/s": ("tokens/s", 1), "token/s": ("tokens/s", 1),
    "gb": ("mb", 1000), "usd": ("$", 1),
}
SCALE = {"million": 10**6, "m": 10**6, "thousand": 1000, "k": 1000, "b": 10**9}
NEG = re.compile(r"\b(?:not|never|no|without|failed to|fails to)\b|未能|没有|并未|未|不")
UNCERTAIN = re.compile(
    r"[<>≤≥~≈]|\b(?:under|over|above|below|less|more|at least|at most|about|"
    r"approximately|may|might|could|will|would|should|if|unless|expected|estimated|unclear|unconfirmed|"
    r"not only|no evidence|not confirmed|did not report|not verified|or|but)\b"
    r"|至少|至多|超过|低于|约|可能|尚未证实|未公布|未报告|未确认"
)


# Keep explicit temporal context in the frame rather than treating its numbers
# as measurements. Relative dates lack an observation-time anchor; abstain.
RELATIVE_TIME = re.compile(
    r"\b(?:today|yesterday|tomorrow|now|currently|recently|previously|formerly|ago)\b"
    r"|\b(?:last|next|this|current|past|previous|following)\s+(?:\d+\s+)?"
    r"(?:days?|weeks?|months?|quarters?|years?)\b"
    r"|\b(?:at present|no longer|not yet)\b"
    r"|今天|昨天|明天|目前|去年|今年|明年|上月|本月|下月"
)
MONTH = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
DURATION = r"(?:\d+(?:\.\d+)?\s*(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?|milliseconds?|ms|s))"
TIME_CONTEXT = re.compile(
    r"\b(?:in|on|as of|since|until|before|after|during|from|through|to|by)\s+\d{4}\b(?!/)"
    r"|\b(?:q[1-4]\s+\d{4}|\d{4}\s+q[1-4])\b"
    r"|\b\d{1,4}/\d{1,2}/\d{1,4}\b"
    rf"|\b{MONTH}\s+(?:\d{{4}}|\d{{1,2}}(?:,?\s+\d{{4}})?)\b"
    rf"|\b\d{{1,2}}\s+{MONTH}(?:\s+\d{{4}})?\b"
    rf"|\b(?:for|after|before|within|during|at)\s+{DURATION}\b"
    r"|\b(?:day|week|month|quarter|year)\s+\d+\b"
    r"|\b\d{1,2}:\d{2}(?::\d{2})?\b"
    r"|\d{4}年(?:\d{1,2}月(?:\d{1,2}[日号])?)?|\d{1,2}月(?:\d{1,2}[日号])?"
)


@lru_cache(maxsize=2048)
def parse(sentence):
    text = sentence.casefold().rstrip(".!。！").replace("％", "%").replace("’", "'")
    if re.search(r"\b(?:not|never)\s+(?:known|clear|sure|reported|proven)\b", text):
        return None
    text = re.sub(r"n't\b", " not", text)
    # Preserve tense carried by a negative auxiliary or failure expression.
    text = re.sub(r"\bfailed to\b", "did not", text)
    text = re.sub(r"\bfails to\b", "does not", text)
    if UNCERTAIN.search(text) or RELATIVE_TIME.search(text) or len(NEG.findall(text)) > 1:
        return None
    # Do not compare speculative ranges or split a multi-clause negation.
    # "Not ... until" changes the temporal scope rather than just polarity.
    if re.search(r"\d\s*[-–—]\s*\d|\bbetween\b", text):
        return None
    if NEG.search(text) and re.search(r"\b(?:and|until)\b|[,;，；]", text):
        return None
    negative = bool(NEG.search(text))
    text = NEG.sub(" ", text)
    values = []
    time_spans = [match.span() for match in TIME_CONTEXT.finditer(text)]

    def replace(match):
        if any(match.start() < end and start < match.end() for start, end in time_spans):
            return match.group()
        # Preserve bare version identifiers before a predicate/metric.
        tail = text[match.end():].lstrip()
        if not match["currency"] and not match["unit"] and re.match(
            r"(?:support\w*|score\w*|achiev\w*|reach\w*|mmlu|latency|throughput|on|"
            r"is|was|are|were|has|had|have|did|does|do)\b", tail
        ) and not re.search(r"\b(?:score\w*|achiev\w*|reach\w*)\s*$", text[:match.start()]):
            return match.group()
        number = Decimal(match["number"].replace(",", ""))
        unit = match["unit"] or ""
        currency = match["currency"] or ""
        if currency and unit in SCALE:
            number *= SCALE[unit]
            unit = ""
        dimension, factor = UNITS.get(unit, (unit, 1))
        values.append((currency + dimension, number * factor))
        return " # "

    text = MEASURE.sub(replace, text)
    # Normalize only known equivalent predicates, retaining past vs present
    # and all other auxiliaries (including perfect and progressive aspects).
    text = re.sub(r"\bdid\s+(?:achieve|score|reach)\b", "scored", text)
    text = re.sub(r"\bdid\s+support\b", "supported", text)
    text = re.sub(r"\bdid\s+have\b", "had", text)
    text = re.sub(r"\bdoes\s+have\b", "has", text)
    text = re.sub(r"\bdo\s+have\b", "have", text)
    text = re.sub(r"\b(?:do|does)\s+(?=achieve\b|score\b|reach\b|support\b)", "", text)
    text = re.sub(r"\b(?:achieved|scored|reached)\b", "scored", text)
    text = re.sub(r"\b(?:achieves?|scores?|reach(?:es)?)\b", "score", text)
    text = re.sub(r"\bsupports\b", "support", text)
    text = re.sub(r"\b(?:the|a|an)\b(?=\s+(?:benchmark|score|latency)\b)", " ", text)
    frame = " ".join(text.split())
    if not re.search(r"[a-z\u4e00-\u9fff]", frame):
        return None
    if not values and not re.search(r"\b(?:support|supported|contamination|enabled|available)\b|支持|污染", frame):
        return None
    return frame, tuple(values), negative


def extract(sources):
    claims = {}
    for source in sources:
        for sentence in sentences(source):
            key = parse(sentence)
            if key and key not in claims:
                claims[key] = AtomicClaim(
                    claim_id=f"CLM-{len(claims)+1:02d}", statement=sentence,
                    category="Empirical Findings",
                )
    return list(claims.values())


def compare(left, right):
    if not left or not right or left[0] != right[0]:
        return Vote.NEUTRAL
    if left[1] == right[1]:
        return Vote.SUPPORT if left[2] == right[2] else Vote.CONTRADICT
    if (not left[2] and not right[2] and len(left[1]) == len(right[1]) == 1
            and left[1][0][0] == right[1][0][0]):
        return Vote.CONTRADICT
    return Vote.NEUTRAL


def evaluate(claim, source):
    wanted = parse(claim.statement)
    quotes = {}
    for sentence in sentences(source):
        vote = compare(wanted, parse(sentence))
        if vote != Vote.NEUTRAL:
            quotes.setdefault(vote, sentence)
    # Internally conflicting reports cannot cast a decisive vote.
    verdict = next(iter(quotes)) if len(quotes) == 1 else Vote.NEUTRAL
    return ClaimVerificationCell(
        claim_id=claim.claim_id, source_id=source.source_id, verdict=verdict,
        evidence_quote=quotes.get(verdict, ""), relevance_score=float(verdict != Vote.NEUTRAL),
    )
