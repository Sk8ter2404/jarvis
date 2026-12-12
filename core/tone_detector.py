"""core/tone_detector.py — cheap pre-LLM tone classifier.

MCU JARVIS reads Tony's mood and adjusts his register on the fly. This is the
tiny pure-Python classifier that runs on every transcribed utterance BEFORE the
LLM call: it scans for stress markers (swearing, urgency words, clipped
imperatives, exclamation, cross-turn repetition) and returns a single tone
label, plus the per-turn system-prompt addendum for that label.

Extracted verbatim from bobert_companion.py so the ~230 lines of tone data +
heuristics live in one small, testable module. The ONLY change vs the inline
version: detect_tone() takes the previous user utterance as a parameter
(prev_user_text) instead of reaching into bobert_companion.conversation_history,
so it stays pure and side-effect-free. bobert_companion keeps a thin wrapper
that supplies prev_user_text from the live history, so every call site is
unchanged. The per-utterance caches (_last_user_tone etc.) stay in the monolith
— they're runtime state, not classification logic.
"""
from __future__ import annotations

import datetime
import re

TONE_DETECTION_ENABLED = True


def night_quiet_enabled() -> bool:
    """NIGHT_QUIET_ENABLED (core/night_quiet.py), read at call time.

    Imported lazily so this module still imports with no package on sys.path
    (`python core/tone_detector.py`); there it keeps the old behaviour (on).
    """
    try:
        from core.night_quiet import night_quiet_enabled as _enabled
    except ImportError:
        return True
    return _enabled()


_STRESS_SWEAR_WORDS = (
    "fuck", "fucking", "fuckin", "shit", "shitty", "damn", "damnit",
    "dammit", "goddamn", "bullshit", "bloody", "bollocks", "wtf",
)

_URGENCY_WORDS = (
    "now", "just", "finally", "hurry", "quick", "quickly", "asap",
    "immediately", "already",
)
# The _URGENCY_WORDS that are urgency on their own; the rest ("now", "just",
# "finally", "already") are mostly filler. Used only by the swear + urgency
# rule when VOICE_MOOD_SWEAR_ALONE_STRESSED is False (v3.0.10).
_REAL_URGENCY_WORDS = ("hurry", "quick", "quickly", "asap", "immediately")

# Words that signal push-back ONLY in context. 'still' used to be a plain
# urgency word, so "I'm still having USB issues" -- the owner REPORTING a
# lingering fault, often the first time he mentions it -- came out 'rushed'
# ("acknowledge in <=5 words, then act"), and with any swear word attached,
# 'frustrated' ("Do NOT explain. Act."). Both registers push the model to
# guess an action when the turn needs a question or a diagnostic. It now
# counts, as frustration, only when the previous JARVIS turn failed or the
# owner is restating himself; on its own it counts for nothing. Multi-word
# phrases that contain it ("still not" in _REPETITION_PHRASES) are unchanged.
_CONTEXT_GATED_FRUSTRATION_WORDS = ("still",)

_REPETITION_PHRASES = (
    "i said", "i told you", "like i said", "as i said",
    "i just said", "for the third time", "for the second time",
    "still not", "why isnt", "why isn't", "why won't", "why wont",
    "you didn't", "you didnt", "that's not", "thats not",
    "no no", "no that's", "no thats",
)
# A bare 'again' (TONE_WEAK_CUE_MAX_WORDS, 2026-12-11; live 12-11 13:57:05 a
# calm 30-word typed line saying "running again" came out frustrated, then 15
# minutes of proactive suppression). Push-back on a short line ("do it
# again") or next to another cue (weak_cue_counts); inside a long sentence
# about his own day, on its own, it is just a word.
_WEAK_REPETITION_WORDS = ("again",)

_TIREDNESS_PHRASES = (
    "im tired", "i'm tired", "im exhausted", "i'm exhausted",
    "im knackered", "i'm knackered", "going to bed", "off to bed",
    "call it a night",
)

_PLAYFUL_MARKERS = (
    "lol", "haha", "hehe", "lmao", "ha ha", "rofl",
)

# Short, imperative-style commands that often signal a stressed user barking an
# order. Only counts when the whole utterance is short (≤3 words) — "wait" in
# the middle of a long sentence isn't stress.
_CLIPPED_IMPERATIVES = (
    "stop", "no", "wait", "now", "go", "do it", "shut up",
    "be quiet", "quiet", "enough", "cancel", "kill it", "abort",
)

# High-energy positive markers. Distinguishes excited utterances from stressed
# ones — both can carry exclamation marks, but excitement pairs them with
# positive content rather than swearing or clipped imperatives.
_EXCITEMENT_PHRASES = (
    "amazing", "awesome", "incredible", "fantastic", "brilliant",
    "excellent", "perfect", "love it", "love this", "i love",
    "let's go", "lets go", "let's do", "lets do", "can't wait",
    "cant wait", "so excited", "so good", "so cool", "yes yes",
    "yesss", "yessss", "woohoo", "woo hoo", "yay", "epic",
    "killer", "nailed it", "beautiful", "magnificent", "splendid",
    "hell yes", "hell yeah", "yeah baby",
)

# Words that read as excitement ONLY when shouted (2+ '!'). Said plainly
# ("yes, open it", "it works now") they are no tone at all, so they are kept
# out of _EXCITEMENT_PHRASES. Shouted, they used to fall to the bare '!!'
# stress rule: "yes!! finally!!" and "we did it!! it works!!" came out
# 'stressed' (audit A87).
_EXCLAIMED_POSITIVE_MARKERS = (
    "it works", "it worked", "it's working", "its working",
    "we did it", "i did it", "you did it", "hooray",
)

# Weak cues count only in pairs ("yes!! finally!!"). Alone each is as often
# exasperation as joy: "YES!! I restarted it!!", "yes!! just shut up!!",
# "finally!! took you long enough!!".
_EXCLAIMED_WEAK_POSITIVE_MARKERS = ("yes", "yeah", "finally")

# Any of these keeps a '!!' stressed even next to a positive marker
# ("yes it's broken!!", "no!! yes!! whatever!!"). Reading an angry owner as
# excited is worse than missing excitement, so the list errs wide.
_EXCLAIMED_NEGATIVE_MARKERS = (
    "no", "not", "never", "stop", "why", "wrong", "broken", "broke",
    "fail", "failed", "failing", "crash", "crashed", "crashing", "error",
    "ugh", "hate", "yeah right", "dont", "doesnt", "didnt", "wont", "cant",
    "isnt", "wasnt", "arent", "couldnt",
    "whatever", "shut up", "idiot", "stupid", "useless", "long enough",
)

# "n't" with a straight or typed curly apostrophe. detect_tone's letter
# filter turns "doesn’t" into "doesn t", which no marker above matches.
_NEGATED_RE = re.compile("n['\u2018\u2019\u02bc]t\\b")

# Local-clock hours when "late-night" applies as a fallback tone. The range
# wraps midnight: 22:00–04:59 inclusive.
_LATE_NIGHT_START_HOUR = 22
_LATE_NIGHT_END_HOUR   = 5


def _is_late_night_hour(now: "datetime.datetime | None" = None) -> bool:
    """True if the local hour falls in the late-night band (22:00–04:59).
    Callers can pass an explicit datetime (tests, the voice-emotion router)."""
    h = (now or datetime.datetime.now()).hour
    return h >= _LATE_NIGHT_START_HOUR or h < _LATE_NIGHT_END_HOUR


def _late_night_tone_applies(now: "datetime.datetime | None" = None) -> bool:
    """True when the CLOCK alone should put JARVIS in the late-night register:
    inside the late-night band AND NIGHT_QUIET_ENABLED is on
    (core/night_quiet.py). The one gate for both clock-driven late-night
    paths: detect_tone()'s fallback tone and core/voice_emotion's mood. The
    raw hour test stays in _is_late_night_hour()."""
    return night_quiet_enabled() and _is_late_night_hour(now)


def _clean(text) -> str:
    """Lowercase, letters/apostrophes/spaces only, whitespace collapsed."""
    s = re.sub(r"[^a-z' ]+", " ", str(text).strip().lower())
    return re.sub(r"\s+", " ", s).strip()


# Words that carry no request of their own: articles, pronouns, auxiliaries,
# question words, politeness and "again"-type fillers. Comparing requests on
# these made every pair of short questions a "restatement" (live 2026-09-29:
# "what time is it" after "what day is it" shared what/is/it -> frustrated ->
# a stressed voice and 15 min of proactive silence).
_RESTATE_FILLER = frozenset((
    "a an the this that these those it its it's i i'm me my you your you're "
    "we us our he him his she her they them their is are was were be been am "
    "do does did done can could would will should shall may might must have "
    "has had what what's whats which who whom whose when where why how "
    "there here to of for in at by with from as and or but if so then than "
    "please now just again still keep keeps kept really very jarvis sir hey "
    "ok okay um uh well also too any some all").split())

# A request that differs only by one of these pairs asks for something else.
_RESTATE_OPPOSITES = (
    ("on", "off"), ("up", "down"), ("open", "close"), ("start", "stop"),
    ("enable", "disable"), ("lock", "unlock"), ("show", "hide"),
    ("more", "less"), ("louder", "quieter"), ("higher", "lower"),
    ("increase", "decrease"), ("next", "previous"), ("yes", "no"),
    ("left", "right"), ("forward", "back"),
    ("brighter", "dimmer"), ("mute", "unmute"), ("add", "remove"),
)
_RESTATE_NUMBER_WORDS = frozenset((
    "zero one two three four five six seven eight nine ten eleven twelve "
    "fifteen twenty thirty forty fifty sixty hundred thousand half quarter "
    "first second third").split())


def _restate_words(text) -> set:
    return {w for w in _clean(text).split() if w not in _RESTATE_FILLER}


def is_restatement(user_text: str, prev_user_text) -> bool:
    """True when ``user_text`` restates ``prev_user_text``: the same request
    again, reworded or padded ("turn off the lights" -> "turn off the lights
    now", "the usb hub keeps dropping out" -> "the usb hub is still dropping
    out"). Compared on the words that carry the request (fillers dropped):
    at least 2 shared, and one contains the other or they mostly overlap
    (Jaccard >= 0.6). A pair that differs by opposites (on/off, up/down) or
    by a number asks for something else, so it never counts. An IDENTICAL
    previous line does not count either -- callers take "previous" from a
    history the current turn may already sit in.

    Shared with core.emotion_tracker so both classifiers agree on what
    "repeating himself" means. Never raises: anything that cannot be read as
    text is simply not a restatement."""
    try:
        if not prev_user_text or not user_text:
            return False
        cur = _clean(user_text)
        prev = _clean(prev_user_text)
        if not prev or not cur or prev == cur:
            return False
        pw, cw = _restate_words(prev), _restate_words(cur)
        shared = pw & cw
        if len(shared) < 2:
            return False
        only_prev, only_cur = pw - cw, cw - pw
        for a, b in _RESTATE_OPPOSITES:
            if ((a in only_prev and b in only_cur)
                    or (b in only_prev and a in only_cur)):
                return False
        if (only_prev & _RESTATE_NUMBER_WORDS
                and only_cur & _RESTATE_NUMBER_WORDS):
            return False
        if pw <= cw or cw <= pw:
            return True
        return len(shared) / len(pw | cw) >= 0.6
    except Exception:
        return False


# A request to hear JARVIS's last line again means the owner did not hear it;
# it is not push-back. Live v2.0.140 "say that again" came out 'frustrated'
# (the "again" marker), which makes the reply terse and apologetic. Matched on
# the WHOLE utterance with nothing but courtesy around it, so a real marker
# still counts: "I said, say that again", "for the last time, repeat that" and
# "open it again" are classified exactly as before. Shared with
# core.emotion_tracker and core.voice_emotion so all three classifiers agree.
#
# Courtesy and "I didn't hear" lead-ins carry no emotion of their own ("eh",
# "sorry, I wasn't listening"); neither does asking for it louder or slower
# ("say that again, louder", "... but slower"). Frustration markers ("ugh",
# "no", "I said", "wrong", swears) are deliberately in NEITHER list.
_REPEAT_FILLER = (r"(?:sorry|i'?m sorry|so sorry|excuse me|jarvis|hey|sir|um|"
                  r"uh|er|erm|eh|huh|what|oh|please|ok|okay|wait|hold on|"
                  r"thanks|thank you|for me|"
                  r"i (?:wasn'?t|was not) (?:listening|paying attention)|"
                  r"i (?:zoned|spaced) out)")
_REPEAT_MODIFIER = (r"(?:(?:but |and )?(?:(?:a (?:bit|little) |much )?"
                    r"(?:louder|slower|more slowly|slowly|more clearly|"
                    r"clearer)|(?:a (?:bit|little) )?more (?:loudly|slowly)))")
_REPEAT_ASK = (
    r"(?:(?:(?:can|could|would|will) you )?(?:please )?"
    r"(?:say (?:that|it|this) (?:again|one more time|once more)|say again|"
    r"say (?:that|the) last (?:part|bit|line|sentence|thing|word|answer)"
    r"(?: again| one more time| once more)|"
    r"repeat(?: (?:that|it|this|yourself|what you (?:just )?said|"
    r"the last (?:part|bit|line|sentence|thing|answer)))?"
    r"(?: again| one more time| once more)?)"
    r"|(?:(?:would|do) you mind )?(?:please )?(?:saying|repeating) "
    r"(?:that|it|this)(?: again| one more time| once more)?"
    r"|come again|(?:i )?beg your pardon|pardon(?: me)?"
    r"|what (?:was|is) that(?: again)?"
    r"|what(?:'d| did) you (?:just )?say(?: again)?"
    r"|(?:i )?(?:missed|didn'?t catch|did not catch|didn'?t hear|"
    r"did not hear|couldn'?t hear|could not hear|didn'?t get)"
    r"(?: that| you| it| what you said)?)")
_REPEAT_REQUEST_RE = re.compile(
    rf"(?:(?:{_REPEAT_FILLER}|{_REPEAT_ASK}|{_REPEAT_MODIFIER}) )*"
    rf"(?:{_REPEAT_FILLER}|{_REPEAT_ASK}|{_REPEAT_MODIFIER})")
_REPEAT_ASK_RE = re.compile(rf"\b{_REPEAT_ASK}\b")


def is_repeat_request(text) -> bool:
    """True when the whole utterance asks JARVIS to repeat himself ("say that
    again", "repeat that", "come again", "pardon", "what was that", "sorry,
    I missed that"), with nothing else in it but courtesy. Never raises."""
    try:
        t = _clean(text)
        if not t or len(t) > 120:
            return False
        return (bool(_REPEAT_REQUEST_RE.fullmatch(t))
                and bool(_REPEAT_ASK_RE.search(t)))
    except Exception:
        return False


# A plain retry (v3.0.11, TONE_PLAIN_RETRY_EXEMPT; live 2026-11-05 14:58:14
# "Jarvis, look again." came out 'frustrated', then voice-mood stressed, then
# 15 minutes of proactive suppression and a stressed voice, on the one word
# "again"). The WHOLE line is a retry with nothing but courtesy around it, so a
# real marker still counts: "no, look again", "ugh, try again", "I said try
# again", "try again, damn it" and "open it again" are classified as before.
_PLAIN_RETRY_RE = re.compile(
    rf"(?:{_REPEAT_FILLER} )*"
    r"(?:(?:can|could|would|will) you )?(?:please )?"
    r"(?:(?:look|try|check|recheck)(?: (?:at )?(?:it|that|this))?"
    r"|(?:have|take) a look)"
    r" (?:again|once more|one more time)"
    rf"(?: {_REPEAT_FILLER})*")


def is_plain_retry(text) -> bool:
    """True when the whole utterance is a plain retry ("look again", "try
    again", "check that again"), with nothing else in it but courtesy. Never
    raises."""
    try:
        t = _clean(text)
        return bool(t) and len(t) <= 120 and bool(_PLAIN_RETRY_RE.fullmatch(t))
    except Exception:
        return False


def plain_retry_carries_no_mood(clean, prev_user_text=None,
                                excl_count: int = 0) -> bool:
    """TONE_PLAIN_RETRY_EXEMPT (core/config.py): the words of this line carry
    no mood because it is a plain retry. "!!" and saying the same retry twice
    running still count as push-back. Shared with core.emotion_tracker. Never
    raises."""
    try:
        return (_config_flag("TONE_PLAIN_RETRY_EXEMPT", False)
                and excl_count < 2
                and is_plain_retry(clean)
                and _clean(clean) != _clean(prev_user_text or "")
                and not is_restatement(clean, prev_user_text))
    except Exception:
        return False


def _config_flag(name: str, old: bool) -> bool:
    """A core.config bool read at CALL time (tests patch core.config). Any
    trouble reading it - no package on sys.path when run as a script - keeps
    ``old``, the behaviour before the flag. Never raises."""
    try:
        from core import config as _cfg
        return bool(getattr(_cfg, name, old))
    except Exception:
        return old


def weak_cue_max_words() -> int:
    """TONE_WEAK_CUE_MAX_WORDS (core/config.py), read at call time; 10 when
    it cannot be read. 0 = a lone weak cue always counts (the old rule).
    Never raises."""
    try:
        from core import config as _cfg
        return max(0, int(getattr(_cfg, "TONE_WEAK_CUE_MAX_WORDS", 10)))
    except Exception:
        return 10


_WEAK_CUE_SWEARS = (
    "fuck", "fucking", "fuckin", "shit", "shitty", "damn", "damnit",
    "dammit", "goddamn", "bullshit", "bloody", "bollocks", "wtf", "crap",
    "hell", "screw", "freaking", "frigging",
)


def weak_cue_counts(clean, excl_count: int = 0, *,
                    extra_cue: bool = False) -> bool:
    """TONE_WEAK_CUE_MAX_WORDS: does a single weak mood word ('again') count
    in this line? Yes on a short line (at most the limit in words), or next to
    another cue - a '!', a swear, a real urgency word, or ``extra_cue`` (a
    restatement, a failed turn, a clipped command, a loud or fast voice).
    Shared with core.emotion_tracker so the two classifiers agree. Never
    raises (True: the old rule)."""
    try:
        limit = weak_cue_max_words()
        t = _clean(clean)
        if limit <= 0 or len(t.split()) <= limit:
            return True
        if extra_cue or int(excl_count or 0) >= 1:
            return True
        for w in _WEAK_CUE_SWEARS + _REAL_URGENCY_WORDS:
            if re.search(r"\b" + re.escape(w) + r"\b", t):
                return True
        return False
    except Exception:
        return True


def swear_alone_stressed() -> bool:
    """VOICE_MOOD_SWEAR_ALONE_STRESSED (core/config.py): True = one swear word
    on its own is stress (the old rule); False (default) = it needs another
    stress signal. Shared with core.emotion_tracker. Never raises."""
    return _config_flag("VOICE_MOOD_SWEAR_ALONE_STRESSED", True)


def quoted_words_ignored() -> bool:
    """VOICE_MOOD_QUOTED_WORDS_IGNORED (core/config.py): True (default) = the
    words of a "say / repeat / quote X" request carry no mood. Shared with
    core.emotion_tracker. Never raises."""
    return _config_flag("VOICE_MOOD_QUOTED_WORDS_IGNORED", False)


# A request to SAY something (live 2026-10-29 18:54:35 and 18:55:16 "Jarvis,
# say <a swear>."): the words are the line to be said, not how he feels, so
# a swear word or "!" inside it is no stress. The WHOLE line has to open with
# the ask, courtesy and "Jarvis" allowed before it: "say <X>", "can you say
# <X>", "I want you to say <X>", "repeat after me <X>", "quote <X>", "have
# him / the robot say <X>". "I said, say it" and "damn it, say something"
# open with something else and are classified as before.
_QUOTE_LEAD = (r"(?:(?:hey|ok|okay|so|and|um+|uh+|well|jarvis|please|now|"
               r"just|sir|go on)\s+)*")
_QUOTE_ASK = (r"(?:(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
              r"(?:just\s+)?(?:i\s+(?:just\s+)?want\s+you\s+to\s+)?"
              r"(?:say|repeat\s+after\s+me|quote)"
              r"|(?:make|have|let|get|tell)\s+(?:him|her|it|them|"
              r"(?:the|my)\s+[a-z']+(?:\s+[a-z']+)?)\s+(?:to\s+)?"
              r"(?:say|quote))")
# "say that / it again", "repeat yourself" ask for JARVIS's last line: a
# repeat request (with a marker after it, push-back), never a quoted line.
# Bare "repeat <X>", "read out", "recite", "pronounce" and "say something /
# anything" quote no words ("Repeat the last command, damn it!" is stress),
# so they are not quote requests and are classified as before.
_QUOTE_REQUEST_RE = re.compile(
    r"^" + _QUOTE_LEAD + _QUOTE_ASK
    + r"\s+(?!(?:that|it|this|again|yourself|what|one more|once more|"
    r"something|anything)\b)\S")


def is_quote_request(text) -> bool:
    """True when the whole utterance asks for words to be SAID ("Jarvis, say
    <X>", "repeat after me <X>", "have him say <X>"; see the block comment).
    A request to repeat JARVIS's last line is is_repeat_request, not this.
    Never raises."""
    try:
        t = _clean(text)
        if not t or len(t) > 200:
            return False
        return _QUOTE_REQUEST_RE.match(t) is not None
    except Exception:
        return False


def detect_tone(user_text: str, prev_user_text: str | None = None,
                prev_turn_failed: bool = False) -> str | None:
    """Classify the emotional tone of a transcribed user utterance.

    Returns one of: 'frustrated' | 'stressed' | 'rushed' | 'tired' |
    'playful' | 'excited' | 'late_night', or None when nothing notable is
    detected (= default calm register, no system-prompt modification).

    `prev_user_text` is the user's PREVIOUS utterance (or None); when it shares
    a majority of content words with this one the user is restating themselves,
    a strong frustration signal. `prev_turn_failed` says JARVIS's previous turn
    did not do what was asked; it defaults to False because the live caller
    has no such signal today. Either one turns a bare 'still' into
    frustration (see _CONTEXT_GATED_FRUSTRATION_WORDS); without them 'still'
    is neutral. 'late_night' is a time-of-day fallback applied only when no
    other tone fires, so explicit signals still win after midnight, and only
    while NIGHT_QUIET_ENABLED is on (see _late_night_tone_applies).

    Pure-Python heuristics only — no LLM call, no model load, side-effect free.
    """
    if not TONE_DETECTION_ENABLED or not user_text:
        return None

    raw = user_text.strip()
    if not raw:
        return None

    excl_count = raw.count("!")

    clean = re.sub(r"[^a-z' ]+", " ", raw.lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        return None

    n_words = len(clean.split())

    # "Say that again" / "sorry, I missed that": he didn't hear, which is no
    # tone at all (only the time-of-day fallback below still applies).
    if is_repeat_request(clean):
        return "late_night" if _is_late_night_hour() else None
    # "Jarvis, say <X>" (VOICE_MOOD_QUOTED_WORDS_IGNORED, v3.0.10): the words
    # are the line to say, so they carry no tone; only the clock still does.
    if quoted_words_ignored() and is_quote_request(clean):
        return "late_night" if _late_night_tone_applies() else None
    # "Look again" (TONE_PLAIN_RETRY_EXEMPT, v3.0.11): a plain retry is no
    # tone either; only the clock still counts.
    if plain_retry_carries_no_mood(clean, prev_user_text, excl_count):
        return "late_night" if _late_night_tone_applies() else None

    def _has_any(phrases) -> bool:
        for p in phrases:
            if re.search(r'\b' + re.escape(p) + r'\b', clean):
                return True
        return False

    has_swear   = _has_any(_STRESS_SWEAR_WORDS)
    has_urgency = _has_any(_URGENCY_WORDS)
    has_repeat  = _has_any(_REPETITION_PHRASES)
    has_tired   = _has_any(_TIREDNESS_PHRASES)
    has_playful = _has_any(_PLAYFUL_MARKERS)
    has_excited = _has_any(_EXCITEMENT_PHRASES)
    is_clipped  = (n_words <= 3 and _has_any(_CLIPPED_IMPERATIVES))
    # A shouted positive ("yes!! finally!!") beats the bare '!!' stress rule
    # below, unless anything in it reads negative (audit A87).
    n_weak_positive = sum(1 for p in _EXCLAIMED_WEAK_POSITIVE_MARKERS
                          if _has_any((p,)))
    exclaimed_positive = (excl_count >= 2
                          and (_has_any(_EXCLAIMED_POSITIVE_MARKERS)
                               or n_weak_positive >= 2)
                          and not _NEGATED_RE.search(raw.lower())
                          and not _has_any(_EXCLAIMED_NEGATIVE_MARKERS))

    # Cross-turn repetition: if the previous utterance shares a majority of its
    # content words with this one, the user is restating — a strong frustration
    # signal even without explicit "I said" markers.
    similar_to_last = is_restatement(clean, prev_user_text)

    # 'still' is push-back only in context. A restatement is frustrated on
    # its own (similar_to_last below), so the one extra case is a 'still'
    # right after a failed turn. Alone it is a status report, not frustration.
    gated_pushback = (prev_turn_failed
                      and _has_any(_CONTEXT_GATED_FRUSTRATION_WORDS))

    # A bare 'again' (TONE_WEAK_CUE_MAX_WORDS): push-back only on a short
    # line or next to another cue.
    if (not has_repeat and _has_any(_WEAK_REPETITION_WORDS)
            and weak_cue_counts(clean, excl_count,
                                extra_cue=(similar_to_last or gated_pushback
                                           or is_clipped))):
        has_repeat = True

    # Priority: frustrated > excited > stressed > rushed > tired > playful >
    # late_night (time-based fallback). Frustration trumps stress because the
    # response strategy differs; excited fires before stressed because both can
    # carry exclamation marks but excitement pairs them with positive markers
    # and no swearing / clipped-imperative pattern.
    # Swear + urgency. With VOICE_MOOD_SWEAR_ALONE_STRESSED False (v3.0.10;
    # live 2026-10-29 18:55:35 "I just want to say it, sir ... <swear>" came
    # out frustrated -> mood stressed -> 15-min mute) the filler words "just",
    # "now", "finally", "already" do not count with a swear ("holy <swear> it
    # finally works" is joy): it needs a real urgency word or a clipped
    # command (a swear with a '!' is 'stressed' below, the same mood).
    # True = any _URGENCY_WORDS word, the old rule exactly.
    if swear_alone_stressed():
        swear_urgency = has_urgency
    else:
        swear_urgency = _has_any(_REAL_URGENCY_WORDS)
    if (has_repeat or similar_to_last or gated_pushback
            or (has_swear and (swear_urgency or is_clipped))):
        return "frustrated"

    if (has_excited or exclaimed_positive) and not has_swear and not is_clipped:
        return "excited"

    # One swear word with nothing else (VOICE_MOOD_SWEAR_ALONE_STRESSED False,
    # v3.0.10; live 2026-10-29 18:53:36 a jokey line) is no stress: it needs
    # an exclamation mark too. Swear + urgency / clipped is 'frustrated' above.
    swear_stress = has_swear and (excl_count >= 1 or swear_alone_stressed())
    if swear_stress or excl_count >= 2 or (is_clipped and excl_count >= 1):
        return "stressed"

    if has_urgency or is_clipped:
        return "rushed"

    if has_tired:
        return "tired"

    if has_playful:
        return "playful"

    if _late_night_tone_applies():
        return "late_night"

    return None


_TONE_HINTS: dict[str, str] = {
    # Rewritten 2026-09-29. The old hint ended "Do NOT explain. Act." -- an
    # order to GUESS: a frustrated owner describing a fault got a random
    # neighbouring action instead of the question or check that would find
    # the cause. Still terse, still no defending the last attempt, but the
    # next move is now a clarifying question or the matching diagnostic.
    "frustrated": (
        "USER_TONE: frustrated — the user appears to be repeating "
        "themselves or pushing back. Skip pleasantries and 'sir' filler, "
        "acknowledge the misfire in a few words ('Apologies, sir.') and do "
        "NOT defend the previous attempt. Do NOT guess at a different "
        "action: if what he wants is unclear, ask ONE short clarifying "
        "question; if he is describing a fault, run the matching "
        "diagnostic or status check and report what it shows. Act "
        "directly only when the request is unambiguous."
    ),
    "stressed": (
        "USER_TONE: stressed — be extra calm, efficient, and skip "
        "pleasantries. One short sentence. No 'sir' embellishments "
        "unless natural. Lead with the action, not the acknowledgement."
    ),
    "rushed": (
        "USER_TONE: rushed — the user wants this done now. Acknowledge "
        "in ≤5 words ('On it.') then act. Skip preamble and framing."
    ),
    "tired": (
        "USER_TONE: tired — speak softer and shorter than usual. Avoid "
        "stat dumps and dry humour. One gentle sentence is plenty."
    ),
    "playful": (
        "USER_TONE: playful — a touch of dry wit lands well here. Still "
        "≤2 sentences, but a quip in character is welcome."
    ),
    "excited": (
        "USER_TONE: excited — match sir's energy without losing the dry "
        "British register. Affirm enthusiastically in one line ('Splendid, "
        "sir.' / 'Quite agree, sir.') and feel free to add a wry quip. "
        "Do NOT damp the mood with caveats or hedging."
    ),
    "late_night": (
        "USER_TONE: late-night — it's past sir's normal hours. Speak "
        "softer and shorter than usual; lean into gentle understatement. "
        "Avoid stat dumps and full status reports unless asked. One quiet "
        "sentence is plenty."
    ),
}


def _tone_system_addendum(tone: str | None) -> str:
    """Per-turn system-prompt addition for a detected tone, or '' when no
    special handling applies (= default register)."""
    if not tone:
        return ""
    hint = _TONE_HINTS.get(tone)
    if not hint:
        return ""
    return "\n\n[Per-turn tone hint]\n" + hint
