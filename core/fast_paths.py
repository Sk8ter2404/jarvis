"""Deterministic pre-LLM answers ("fast paths").

A few questions have exactly one right answer that JARVIS already holds, and
the local model is both slow and unreliable at them (live 2026-09-29):

  * relative dates: "what's the date tomorrow", "how many days until
    Christmas", "how long until Friday" (core/date_math.py does the math);
  * "what did I just ask you" / "what was my last question": answered from
    this conversation's history with the most recent PRIOR owner utterance,
    never the current one (the LLM route answered "You just asked me what you
    had previously asked me, sir.");
  * "what's my name" / "do you know my name": answered from the configured
    owner name (core.config.USER_NAME). The LLM route sent it to the camera
    (recognize_face -> "I don't see a face right now, sir."). With no name
    configured this does NOT match, so the turn falls through to the LLM and
    nothing is ever invented.
  * "who am I" / "do you know who I am" (v2.0.148): the same configured name
    ("You're Alex, sir."). Live v2.0.140 it ran recognize_face and answered
    "I don't see a face right now, sir." These were camera looks since v1.55,
    for a real reason: the owner stepped out of frame, asked "who am I" and
    got his name back, i.e. JARVIS claimed to SEE someone it did not. That
    reason is kept, not dropped: the reply names who JARVIS is set up for and
    never claims a sighting, and every presence / recognition phrasing ("who
    is this", "who's here", "who am I looking at", "do you recognize me",
    "can you see me") still never matches, so it stays a live camera look
    (and the prompts' camera rule still governs it). No name configured =
    no match, as above.
  * "what was the first thing I asked you (today / in this conversation)",
    "what did I ask you first" (v2.0.148): the first owner utterance of THIS
    process session. conversation_history cannot answer it (it is trimmed
    from the front, and a blue-green handoff seeds it with the previous
    process's tail), so the monolith keeps the session's opening utterances
    itself (bobert_companion._session_opening_turns) and passes them in.
  * "what time is it in London" (v2.0.148): core/world_clock.py. Live
    v2.0.140 get_time (the LOCAL clock) was voiced as "It is 10:17 PM in
    London, sir." when London was at 4:17 AM.
  * "what time is it" / "what's the time" / "what's the date and time"
    (2026-10-02): the time HERE, from the same ``now`` (local_time_answer).
    Live it went through the LLM's get_time round (~4 s) while the date and
    the world clock were instant.
  * spoken arithmetic, "what's 12 times 7" / "144 divided by 12" / "2 to the
    power of 10" (2026-10-01): core/spoken_math.py, evaluated exactly. The
    09-05 live diagnostic found operator words never reached the calculator
    (the local model answered from its head). Only a WHOLE-utterance
    expression with a number on both sides of each operator matches; "what
    times does the store open" falls through untouched.
  * "what can you do (for me)" (v3.0.6): a fixed overview of the real skills
    (capability_reply), each phrase kept only while an action backs it. Live
    2026-10-28 the model claimed "I can manage your schedule". v3.0.8: the
    short form (capability_short_reply) names the most useful few and offers
    the rest; a yes or "what else can you do" right after gets them.
  * "why is the RAM so high" / "what's using all my memory" (v3.0.7): the
    loaded system_pulse skill's memory_answer (the percent, the biggest
    memory users). The one fast path that reads live state; see
    is_memory_question.

Recall never returns a recall question itself or a bare wake phrase
("Jarvis", "hey Jarvis, wake up"): both are skipped (_skip_for_recall).

``match(text, now=..., history=..., owner_name=..., session_turns=...)``
returns a ``FastAnswer(kind, reply)`` or None. The monolith calls it right
before the LLM dispatch (bobert_companion._run_fast_paths, gated by
FAST_PATHS_ENABLED) and speaks the reply itself. Every grammar is anchored on
the whole utterance, so commands and other domains fall through untouched.
Stdlib only, no I/O (but the memory answer, which the loaded system_pulse
skill reads, and the "what can you do" sign-in gates, which check that a
token file exists), never raises.

The recall helpers are shared with core.actions._act_session_memory_recall so
the LLM route can never recall the current utterance either.
"""
from __future__ import annotations

import re
from typing import NamedTuple, Optional

from core import date_math, spoken_math, wake_prefix, world_clock
from core.date_math import normalize


class FastAnswer(NamedTuple):
    kind: str    # "owner-name" | "owner-identity" | "last-utterance" |
    #              "first-utterance" | "world-clock" | "time" |
    #              "arithmetic" | "capabilities" | "capabilities-more" |
    #              "memory-users" | "memory-free" | "timer-ask-duration" |
    #              "self-identity" | "trail-off" |
    #              "memory-capacity" | "memory-newest" | "subnet-hosts" |
    #              "prime" | "arithmetic-followup" | "percent" |
    #              a date_math kind
    reply: str


# ── "what's my name" ───────────────────────────────────────────────────────

_NAME_RES = tuple(re.compile(p) for p in (
    r"what is my (?:first )?name",
    r"(?:do|did) you (?:know|remember) (?:my (?:first )?name|"
    r"what my (?:first )?name is)",
    r"you (?:know|remember) my (?:first )?name",
    r"(?:(?:can|could) you )?(?:tell me|say) my (?:first )?name",
    r"what am i called",
))


def is_name_question(text) -> bool:
    """True for "what's my name" style questions only. "who am I" is
    is_identity_question; "who is this", "do you recognize me" are camera
    looks and never match either."""
    t = normalize(text)
    return any(rx.fullmatch(t) for rx in _NAME_RES)


def name_reply(owner_name) -> Optional[str]:
    """The spoken answer, or None when no name is configured (the caller then
    lets the LLM answer; a name is never invented)."""
    name = owner_name.strip() if isinstance(owner_name, str) else ""
    return f"Your name is {name}, sir." if name else None


# ── "who am I" ─────────────────────────────────────────────────────────────
# Whole-utterance only. "who am I looking at / talking to / speaking with",
# "who is this", "who's here", "do you recognize me", "can you see me" are
# presence or recognition questions and stay a live camera look.

_IDENTITY_RES = tuple(re.compile(p) for p in (
    r"who am i",
    r"(?:(?:can|could) you )?(?:tell me|remind me) who i am",
))
_KNOW_IDENTITY_RES = tuple(re.compile(p) for p in (
    r"(?:do |did )?you (?:know|remember) who i am",
))


def is_identity_question(text) -> bool:
    """True for "who am I" / "do you know who I am" (owner identity from the
    configured name, never a camera look)."""
    t = normalize(text)
    return any(rx.fullmatch(t) for rx in _IDENTITY_RES + _KNOW_IDENTITY_RES)


def identity_reply(text, owner_name) -> Optional[str]:
    """ "You're Alex, sir." ("Of course, sir. You're Alex." to "do you know
    who I am"), or None when no name is configured. Names who JARVIS is set
    up for; never claims to see anyone."""
    name = owner_name.strip() if isinstance(owner_name, str) else ""
    if not name:
        return None
    t = normalize(text)
    if any(rx.fullmatch(t) for rx in _KNOW_IDENTITY_RES):
        return f"Of course, sir. You're {name}."
    return f"You're {name}, sir."


# ── "who are you" (2026-12-11) ─────────────────────────────────────────────
# JARVIS's own identity. Live 13:57 the model answered "I am JARVIS, sir's
# own assistant." - the prompt's identity line, read with "sir" as a name.
# Whole-utterance only: "who are you talking to / calling", "who is this"
# and "what are you doing" never match. The reply names nobody, so it is
# safe for anyone the turn gate admits.

_SELF_IDENTITY_RES = tuple(re.compile(p) for p in (
    r"who are you(?: exactly| again| then)?",
    r"what is your name(?: again)?",
    r"(?:(?:can|could|would) you )?tell me who you are",
    r"(?:(?:can|could|would) you )?introduce yourself",
))
SELF_IDENTITY_REPLY = "I'm JARVIS, your assistant, sir."


def is_self_identity_question(text) -> bool:
    """True for "who are you" / "what's your name" / "introduce yourself"
    (JARVIS's own identity, never the owner's). Never raises."""
    try:
        t = normalize(text)
        return any(rx.fullmatch(t) for rx in _SELF_IDENTITY_RES)
    except Exception:
        return False


# ── a trailed-off ask (2026-12-11) ─────────────────────────────────────────
# Live 14:04 "yo can you uh what was i gonna ask" reached the model, which
# declined it as a recall it could not check and offered a note for Claude.
# The forgot-phrase must END the line (a short fragment may lead it), so
# "what was I going to ask about the printer" is a real question and never
# matches; "what did I just ask you" stays the last-utterance recall.

_TRAIL_FORGOT = (
    r"(?:what was i (?:gonna|going to|about to) (?:ask|say)(?: you)?"
    r"|i (?:forgot|forget|forgotten) what i was (?:gonna|going to|about to)"
    r" (?:ask|say)(?: you)?"
    r"|(?:i )?(?:forgot|lost) my train of thought"
    r"|never ?mind i (?:forgot|forget))")
_TRAIL_OFF_RE = re.compile(
    r"(?:[a-z0-9']+ ){0,10}" + _TRAIL_FORGOT)
TRAIL_OFF_REPLY = "Take your time, sir."


def is_trailing_off(text) -> bool:
    """True when the owner's line trails off into "what was I gonna ask" /
    "I forgot what I was going to say" / "lost my train of thought" (at most
    ten words of fragment before it). Never raises."""
    try:
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        return bool(t) and _TRAIL_OFF_RE.fullmatch(t) is not None
    except Exception:
        return False


# ── "what did I just ask you" ──────────────────────────────────────────────
# <v> names what is being recalled; it picks the reply wording. "what'd"
# normalises to "whatd" (date_math.normalize drops the apostrophe).

_WHAT_DID = r"(?:what did|whatd)"
_RECALL_RES = tuple(re.compile(p) for p in (
    r"(?:what (?:did|do)|whatd) i just (?P<v>ask|say|tell)(?: to)?"
    r"(?: you| jarvis)?(?: to do)?",
    _WHAT_DID + r" i (?P<v>ask|say|tell)(?: you| to you)? (?:just now|"
    r"a (?:moment|second|minute|sec) ago|last|previously)",
    r"what (?:was|is) (?:my|the) (?:last|previous|most recent|prior) "
    r"(?P<v>question|request|command)(?: i asked(?: you)?| to you)?",
    r"what was the last (?:thing|question) i (?P<v>asked|said)"
    r"(?: you| to you)?",
    r"what was i just (?P<v>asking|saying)(?: you| to you)?",
    r"(?:(?:can|could) you )?(?:repeat|remind me(?: of)?|tell me) "
    r"(?:my|the) (?:last|previous) (?P<v>question|request)",
    r"(?:(?:can|could) you )?(?:repeat|remind me|tell me) what i just "
    r"(?P<v>asked|said)(?: you| to you)?",
    r"do you (?:remember|know) (?:what i just (?P<v>asked|said)"
    r"(?: you| to you)?|(?:my|the) (?:last|previous) (?P<v2>question|request))",
))
_VERBS = {"ask": "ask", "asked": "ask", "asking": "ask",
          "say": "say", "said": "say", "saying": "say", "tell": "say",
          "told": "say",
          "question": "question", "request": "request",
          "command": "command"}

# Looser detector for the ACTION path (the LLM hands session_memory_recall the
# question "verbatim", which may be a paraphrase): a current-conversation
# recall mention, with no time reference that points at an EARLIER session.
_LOOSE_RECALL_RE = re.compile(
    r"\bjust (?:ask|asked|asking|say|said|saying|tell|told)\b"
    r"|\b(?:last|previous|prior|most recent) (?:question|request|command|"
    r"message)\b"
    r"|\blast thing i (?:asked|said)\b"
    r"|\b(?:ask|asked|say|said)(?: you| to you)? (?:just now|"
    r"a (?:moment|second|minute|sec) ago)\b")
_PAST_SESSION_RE = re.compile(
    r"\b(?:yesterday|last (?:night|week|month|year|time|session)|"
    r"this (?:morning|afternoon|evening|week)|earlier today|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"\d+ (?:days?|weeks?|hours?) ago)\b")


# "what was the first thing I asked you (today / in this conversation)".
# <v> names what is being recalled, as in _RECALL_RES.
_SCOPE = (r"(?: (?:today|tonight|so far|(?:in )?(?:this|our) "
          r"(?:conversation|session|chat)|since you (?:started|started up|"
          r"came up|came online|booted|booted up|woke up)))?")
_YOU = r"(?: you| to you| of you)?"
_FIRST_RES = tuple(re.compile(p + _SCOPE) for p in (
    r"what (?:was|is) the (?:very )?first (?:thing|question) i "
    r"(?P<v>asked|said)" + _YOU,
    r"what (?:was|is) the (?:very )?first thing i (?P<v>told) you",
    r"what (?:was|is) my (?:very )?first (?P<v>question|request|command)",
    _WHAT_DID + r" i (?P<v>ask|say|tell)" + _YOU + r" first",
    _WHAT_DID + r" i first (?P<v>ask|say|tell)" + _YOU,
    r"(?:(?:can|could) you )?(?:tell me|remind me(?: of)?|repeat) "
    r"(?:what i (?P<v>asked|said)" + _YOU + r" first|the (?:very )?first "
    r"thing i (?P<v2>asked|said)" + _YOU + r"|my (?:very )?first "
    r"(?P<v3>question|request))",
    r"do you (?:remember|know) (?:what i (?P<v>asked|said)" + _YOU +
    r" first|the (?:very )?first thing i (?P<v2>asked|said)" + _YOU +
    r"|my (?:very )?first (?P<v3>question|request))",
))
# The action path's paraphrase detector (the LLM's argument): a "first thing
# I asked" mention with no earlier-session time reference. It needs the
# ASKING, BY THE OWNER, in every form: "the first thing the user asked", "his
# first question", "what I asked you first", "what did the user say first".
# A bare "first thing" is not enough — "what was the first thing I worked on
# today" / "the first thing we did today" are work-history questions for the
# session index, not the opening utterance — and neither is someone else
# asking: "the first thing you said to me today" (JARVIS), "what did my mom
# say first", "what the doctor said first", "the first message they sent".
# "he" / "they" count only when the argument itself names the user as whom
# they stand for ("user wants the first thing they asked").
_OWNER = r"(?:i|the user|user|the owner|owner|sir)"
_OWNER_PRONOUN = r"(?:he|they)"


def _loose_first_re(asker: str):
    return re.compile(
        r"\b(?:first|earliest|opening) (?:thing|question|request|command|"
        rf"message)s? (?:that )?{asker}(?: had| has| have)? (?:ever |just )?"
        r"(?:asked|said|told|gave|sent|ask|say|tell)\b"
        rf"|\b{asker} (?:ask|asked|say|said|tell|told)"
        r"(?: you| to you| jarvis)? first\b"
        rf"|\b{asker} first (?:ask|asked|say|said|tell|told)\b")


_LOOSE_FIRST_RE = re.compile(
    _loose_first_re(_OWNER).pattern
    + r"|\b(?:my|his|users?|owners?|sirs?) (?:very )?(?:first|earliest|"
    r"opening) (?:question|request|command)\b")
_LOOSE_FIRST_PRONOUN_RE = _loose_first_re(_OWNER_PRONOUN)
_USER_NAMED_RE = re.compile(r"\b(?:users?|owners?)\b")


def first_recall_verb(text) -> Optional[str]:
    """"ask" / "say" / "question" / "request" / "command" when ``text`` is a
    "what was the first thing I asked" question (strict, whole-utterance),
    else None."""
    t = normalize(text)
    for rx in _FIRST_RES:
        m = rx.fullmatch(t)
        if m:
            g = m.groupdict()
            v = g.get("v") or g.get("v2") or g.get("v3") or "ask"
            return _VERBS.get(v, "ask")
    return None


def is_first_utterance_question(text, *, loose: bool = False) -> bool:
    """True when ``text`` asks for the owner's FIRST utterance of this
    session. ``loose`` also accepts a paraphrase that merely mentions "the
    first thing I asked" (the action path), but never one with an earlier-
    session time reference ("the first thing I asked you yesterday")."""
    if first_recall_verb(text):
        return True
    if not loose:
        return False
    t = normalize(text)
    asked = bool(_LOOSE_FIRST_RE.search(t)) or bool(
        _LOOSE_FIRST_PRONOUN_RE.search(t) and _USER_NAMED_RE.search(t))
    return asked and not _PAST_SESSION_RE.search(t)


# A bare wake / attention phrase is not something he asked ("Jarvis", "hey
# Jarvis", "Jarvis, wake up", "are you there"): recall skips it.
_WAKE_ONLY_RE = re.compile(
    r"(?:(?:hey|hi|hello|ok|okay|yo|oh) )*"
    r"(?:jarvis(?: (?:wake up|are you (?:there|awake|up|listening)|"
    r"you there))?|wake up(?: jarvis)?|are you (?:there|awake|listening)"
    r"(?: jarvis)?)")


def is_wake_only(text) -> bool:
    """True when ``text`` is only a wake / attention phrase."""
    if not isinstance(text, str):
        return False
    t = " ".join(re.sub(r"[^a-z' ]+", " ", text.lower()).split())
    if t and _WAKE_ONLY_RE.fullmatch(t):
        return True
    # A wake behind lead interjections ("Um, Jarvis.", "So Jarvis, are you
    # there?"): the wake-word gate admits it (core.wake_prefix, word 1-3), so
    # it is a wake here too when nothing but a wake phrase follows the name.
    if wake_prefix.has_wake_prefix(text):
        rest = wake_prefix.strip_wake_lead(text)
        r = " ".join(re.sub(r"[^a-z' ]+", " ", rest.lower()).split())
        return not r or bool(_WAKE_ONLY_RE.fullmatch(r))
    return False


# A STORED owner utterance that was itself a recall question, for recall to
# skip. Deliberately tighter than the loose ACTION-argument detectors above:
# those see the LLM's paraphrase of the question being asked right now,
# while these see every real thing he said. It needs a recall lead AND the
# owner as the one who asked / said, so "what's the first thing on my
# calendar today", "read me the first message in my inbox", "remind me to
# call mom first thing in the morning", "read me my last message" and "what
# did the caller just say" are real requests and ARE recalled (review F1 /
# F2). The lead also takes "what'd" (normalised "whatd"), a yes/no "did I
# ..." and "go back to ...": "what'd I just ask you", "did I just ask you
# something" and "go back to my last question" are recall questions (the
# base's loose skip caught them; the second review found them recalled
# verbatim), while "cancel my last command" still has no lead and is a real
# request.
_RECALL_LEAD_RE = re.compile(
    r"\b(?:what|whatd|which|remind|tell me|repeat|remember|recall|did i|"
    r"go back|back to)\b")
_SELF_RECALL_RE = re.compile(
    r"\b(?:first|last|previous|prior|most recent|earliest|opening) "
    r"(?:thing|question|request|command)s? (?:that )?i (?:had |have )?"
    r"(?:ever |just )?(?:asked|said|told|gave|ask|say|tell)\b"
    r"|\bi (?:just|first|last) (?:ask|asked|say|said|tell|told)\b"
    r"|\bi (?:ask|asked|say|said|tell|told)(?: you| to you| jarvis)? "
    r"(?:first|last|just now|earlier|before (?:this|that)|"
    r"a (?:moment|second|minute|sec|while) ago|at the (?:start|beginning)|"
    r"when you (?:started|started up|booted|booted up|came online|came up|"
    r"woke up))\b"
    r"|\bmy (?:very )?(?:first|last|previous|prior|most recent|earliest|"
    r"opening) (?:question|request|command)\b"
    r"|\bwhat (?:was|were) i (?:just )?(?:asking|saying)\b")


def is_stored_recall_question(text) -> bool:
    """True when a STORED owner utterance was itself a recall question ("what
    did I just ask you", "what was the first thing I asked", "what's the
    earliest thing I asked you today"): recall skips it. Never an ordinary
    request that merely mentions "first thing" / "last message"."""
    if recall_verb(text) or first_recall_verb(text):
        return True
    t = normalize(text)
    return bool(_RECALL_LEAD_RE.search(t) and _SELF_RECALL_RE.search(t)
                and not _PAST_SESSION_RE.search(t))


def _skip_for_recall(text) -> bool:
    """An owner utterance recall never returns: a recall question (last OR
    first, see is_stored_recall_question) or a bare wake phrase. Stored
    utterances are judged by the tight detector, never the loose action-
    argument ones (those matched "the first thing on my calendar")."""
    return is_stored_recall_question(text) or is_wake_only(text)


def recall_verb(text) -> Optional[str]:
    """"ask" / "say" / "question" / "request" / "command" when ``text`` is a
    "what did I just ask/say" question (strict, whole-utterance), else None."""
    t = normalize(text)
    for rx in _RECALL_RES:
        m = rx.fullmatch(t)
        if m:
            v = m.groupdict().get("v") or m.groupdict().get("v2") or "ask"
            return _VERBS.get(v, "ask")
    return None


def is_last_utterance_question(text, *, loose: bool = False) -> bool:
    """True when ``text`` asks for the owner's previous utterance in THIS
    conversation. ``loose`` also accepts a paraphrase that merely mentions
    "just asked" / "last question" (the action path), but never one with an
    earlier-session time reference ("what did I ask you yesterday")."""
    if recall_verb(text):
        return True
    if not loose:
        return False
    t = normalize(text)
    return bool(_LOOSE_RECALL_RE.search(t)) and not _PAST_SESSION_RE.search(t)


def _clean_utterance(s: str) -> str:
    s = " ".join(s.split())
    # The lead fillers + wake word off the front: core.wake_prefix, the same
    # rule the wake-word gate admits a turn on (this module used to keep its
    # own regex that took only "Jarvis" / "hey|ok|okay Jarvis").
    s = wake_prefix.strip_wake_lead(s).strip() or s
    s = s.rstrip(" ?!.,;:")
    if len(s) > 200:
        s = s[:197].rstrip() + "..."
    return s


def prior_owner_utterance(history, *, skip_newest: bool = False
                          ) -> Optional[str]:
    """The most recent PRIOR owner utterance in ``history`` (a
    conversation_history-shaped list), cleaned for speech, or None.

    Never the current utterance:
      * ``skip_newest`` drops the newest user entry — pass it when the current
        turn is already recorded (the LLM path appends the user message before
        any action runs; see recall_turn_recorded);
      * an entry that is itself a recall question ("what did I just ask",
        "what was the first thing I asked") is skipped, so asking twice
        recalls the same real question instead of the previous recall
        question; so is a bare wake phrase ("Jarvis", "hey Jarvis, wake up").
    """
    users = []
    for m in history or ():
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                users.append(c)
    if skip_newest and users:
        users.pop()
    for c in reversed(users):
        if _skip_for_recall(c):
            continue
        cleaned = _clean_utterance(c)
        if cleaned:
            return cleaned
    return None


def first_owner_utterance(session_turns) -> Optional[str]:
    """The FIRST owner utterance of this session, cleaned for speech, or
    None. ``session_turns`` is the monolith's record of the session's opening
    owner utterances, oldest first (bobert_companion._session_opening_turns,
    never conversation_history: that is trimmed and may hold a previous
    process's tail). Recall questions and bare wake phrases are skipped, the
    same rule as prior_owner_utterance."""
    for c in session_turns if isinstance(session_turns, (list, tuple)) else ():
        if not isinstance(c, str) or not c.strip() or _skip_for_recall(c):
            continue
        cleaned = _clean_utterance(c)
        if cleaned:
            return cleaned
    return None


_FIRST_FOUND = {
    "ask": 'The first thing you asked me this session was: "{u}", sir.',
    "say": 'The first thing you said to me this session was: "{u}", sir.',
    "question": 'Your first question this session was: "{u}", sir.',
    "request": 'Your first request this session was: "{u}", sir.',
    "command": 'Your first command this session was: "{u}", sir.',
}
_FIRST_NONE = {
    "ask": "You haven't asked me anything else this session yet, sir.",
    "say": "You haven't said anything else to me this session yet, sir.",
    "question": "There's no earlier question from you this session, sir.",
    "request": "There's no earlier request from you this session, sir.",
    "command": "There's no earlier command from you this session, sir.",
}
# The start of the session is gone: "forget the last hour" / "reset memory"
# purged the recorded first utterance, or a blue-green handoff arrived
# without a record of it while the conversation shows he DID say something
# (the monolith latches this, _session_opening_lost, for the rest of the
# session: every later utterance is NOT the first thing he asked). Or the
# record holds nothing real, yet the history shows an earlier owner turn.
# Never claim nothing was asked, never name a later turn as the first, and
# never recite from the history either — it is only a tail (not the start),
# and after a forget reciting it would undo the forget.
_FIRST_UNKNOWN = ("I no longer have the start of this session on record, "
                  "sir.")


def first_utterance_reply(text, session_turns, history=None, *,
                          skip_newest: bool = False,
                          start_lost: bool = False) -> str:
    """The spoken answer to "what was the first thing I asked" — the first
    owner utterance of this session, or an honest line when there is none:
    "nothing earlier", or, when ``start_lost`` (the monolith's latch: a
    forget / reset purged the start, or a handoff came without it) or when
    ``history`` (conversation_history; the current turn skipped as in
    prior_owner_utterance) shows an earlier owner utterance the record does
    not hold, that the start is not on record."""
    if start_lost:
        return _FIRST_UNKNOWN
    verb = first_recall_verb(text) or _guess_verb(text)
    first = first_owner_utterance(session_turns)
    if first is None:
        if history and prior_owner_utterance(
                history, skip_newest=skip_newest) is not None:
            return _FIRST_UNKNOWN
        return _FIRST_NONE[verb]
    return _FIRST_FOUND[verb].format(u=first)


def recall_turn_recorded(history, action: str = "session_memory_recall"
                         ) -> bool:
    """True when the newest user entry in ``history`` IS the current turn:
    an assistant entry after it carries the ``action`` token, i.e. the LLM
    path appended this turn's user message and then emitted the action.
    False on the pre-LLM paths (chain resolver, controlled mode), where the
    current utterance is not in the history yet."""
    tagged = False
    for m in reversed(list(history or ())):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "user":
            return tagged
        if role == "assistant" and action in str(m.get("content") or ""):
            tagged = True
    return False


_FOUND = {
    "ask": 'You asked me: "{u}", sir.',
    "say": 'You said: "{u}", sir.',
    "question": 'Your last question was: "{u}", sir.',
    "request": 'Your last request was: "{u}", sir.',
    "command": 'Your last command was: "{u}", sir.',
}
_NONE = {
    "ask": "You haven't asked me anything else in this conversation yet, sir.",
    "say": ("You haven't said anything else to me in this conversation yet, "
            "sir."),
    "question": "There's no earlier question from you in this conversation, "
                "sir.",
    "request": "There's no earlier request from you in this conversation, "
               "sir.",
    "command": "There's no earlier command from you in this conversation, "
               "sir.",
}


def _guess_verb(text) -> str:
    t = normalize(text)
    if re.search(r"\b(?:say|said|saying|tell|told)\b", t):
        return "say"
    for noun in ("question", "request", "command"):
        if re.search(rf"\b{noun}\b", t):
            return noun
    return "ask"


def last_utterance_reply(text, history, *, skip_newest: bool = False) -> str:
    """The spoken answer to "what did I just ask/say" — the prior utterance,
    or an honest "nothing earlier" line. Never the current utterance."""
    verb = recall_verb(text) or _guess_verb(text)
    prior = prior_owner_utterance(history, skip_newest=skip_newest)
    if prior is None:
        return _NONE[verb]
    return _FOUND[verb].format(u=prior)


# ── the one entry point ────────────────────────────────────────────────────

# ── "are you ok" / "run a system check" (2026-10-01) ──────────────────────
# The 09-05 live diagnostic: both got a pass from the model's head ("Quite
# right, sir. Always operational.") or an off-topic CPU readout. The answer
# needs the LIVE self-diagnostic, so match() never answers these itself — the
# monolith's _run_self_check_shortcut runs the action and speaks its summary.
# Whole-utterance only: "are you ok with that" is a conversation, and the
# liveness questions ("are you there", "can you hear me") keep their own
# instant answer.
_OKAY = r"(?:ok|okay|alright|all right)"
_SELF_CHECK_RES = tuple(re.compile(p) for p in (
    rf"^(?:are|r) (?:you|u)(?: doing| feeling)? {_OKAY}$",
    rf"^(?:you|u) {_OKAY}$",
    rf"^is everything {_OKAY}(?: with you)?$",
    r"^(?:(?:please )?(?:run|do|perform|start|give me)(?: me)?"
    r"(?: a| an| the| your)?(?: quick| full| complete)? )?"
    r"(?:system|systems|self|health) ?(?:check|test|diagnostic|diagnostics)"
    r"(?: on yourself)?$",
    r"^(?:please )?(?:run|do|perform|start)(?: a| an| the| your)?"
    r"(?: full| complete)? (?:self )?diagnostics?$",
    r"^check yourself$",
))


def is_self_check_request(text) -> bool:
    """True for a whole-utterance self-check request: "are you ok", "run a
    system check", "run a diagnostic", "check yourself". Never raises."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        t = normalize(text).replace("-", " ")
        t = re.sub(r"\s+", " ", t).strip()
        return any(rx.match(t) for rx in _SELF_CHECK_RES)
    except Exception:
        return False


# ── "what timers do I have" (2026-10-01) ───────────────────────────────────
# "list_timers can make things up" (09-05 live diagnostic): the local model
# answered timer questions in its own words. The answer is the timer store's,
# so a whole-utterance listing question never reaches the model — the
# monolith's _run_timer_list_shortcut runs list_timers and speaks its line.
# Setting / cancelling a timer never matches.
# Live 2026-10-28 18:03 "Do I have any timers or reminders running?" and
# 17:55 "How long is left on that timer?" both missed (no "X or Y" pair, no
# "that") and went through the model (~4.5 s to first word); both now read
# the store (describe_timers via list_timers).
_TIMER_ONE = r"(?:timers?|reminders?|countdowns?)"
_TIMERS_N = rf"(?:{_TIMER_ONE}(?: (?:or|and) (?:any )?{_TIMER_ONE})?)"
_TIMER_THE = r"(?:my|the|that|this|our)"
_TIMER_STATE_W = r"(?:running|set|going|active|pending|on)"
_TIMER_LIST_RES = tuple(re.compile(p) for p in (
    rf"^(?:can you |could you |would you )?(?:list|show|read|tell me|give me|"
    rf"check|read out|read me)(?: me)?(?: all)?(?: of)? (?:my |the |our |any )?"
    rf"(?:active |running |current |pending )?{_TIMERS_N}(?: {_TIMER_STATE_W})?$",
    rf"^(?:what|which) {_TIMERS_N} (?:do i have|have i got|are "
    rf"{_TIMER_STATE_W}|is {_TIMER_STATE_W}|do i have {_TIMER_STATE_W})$",
    rf"^(?:do i have|have i got|are there|is there|got) (?:any|a) "
    rf"(?:active |running |pending )?{_TIMERS_N}(?: {_TIMER_STATE_W})?$",
    rf"^any (?:active |running |pending )?{_TIMERS_N}(?: {_TIMER_STATE_W})?$",
    rf"^how (?:much time|long) (?:is |do i have )?(?:left|remaining) on "
    rf"{_TIMER_THE} (?:\w+ )?{_TIMER_ONE}$",
    rf"^what is left on {_TIMER_THE} (?:\w+ )?{_TIMER_ONE}$",
    rf"^(?:when|what time) (?:does|will|is) {_TIMER_THE} (?:\w+ )?timer "
    r"(?:go off|going off|done|due)$",
))


def is_timer_list_request(text) -> bool:
    """True for a whole-utterance "what timers / reminders do I have"
    question. Never raises."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        return any(rx.match(t) for rx in _TIMER_LIST_RES)
    except Exception:
        return False


# ── "what reminders do I have" (v3.0.36) ──────────────────────────────────
# Live 2026-12-11: "what reminders do I have" / "do I have any reminders
# pending" matched the timer grammar above and read only the timers ("No
# timers are running") while a 9 PM reminder alarm and a reminders-list item
# were set; "what did I ask you to remind me about" was answered from chat
# memory (it named an item already removed). A listing question that says
# "reminder(s)", or asks what he was to be reminded of, reads EVERY reminder
# store (list_reminders, skills/shopping_list). Time-left questions about
# one reminder stay with the timers.
_REMIND_ABOUT_RES = tuple(re.compile(p) for p in (
    r"^what (?:did|do|have) i (?:ask|asked|tell|told|want|wanted) you to "
    r"remind me (?:about|of|to do|for)$",
    r"^what (?:did|have) i (?:ask|asked) you to remind me$",
    r"^what (?:am i|was i) (?:supposed|meant) to (?:remember|be reminded "
    r"(?:about|of))$",
    r"^what (?:are|were) (?:my|the) reminders(?: for today)?$",
    r"^what (?:are|were) you (?:supposed|meant) to remind me (?:about|of)$",
))


def is_reminder_list_request(text) -> bool:
    """True for a whole-utterance question about his reminders ("what
    reminders do I have", "do I have any reminders pending", "what did I
    ask you to remind me about"). A timers-only question never matches, nor
    "how long is left on my reminder". Never raises."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        if any(rx.match(t) for rx in _REMIND_ABOUT_RES):
            return True
        if not re.search(r"\breminders?\b", t):
            return False
        if re.match(r"^(?:how|what is left|when)\b", t):
            return False
        return any(rx.match(t) for rx in _TIMER_LIST_RES)
    except Exception:
        return False


# ── "how much time is left on that" right after a timer (2026-12-11) ──────
# Live 13:40 the bare "on that" missed the grammar above (it needs a timer
# noun), so the model invented "four minutes and fifty-two seconds", the
# reading validator withheld it, and the follow-up apologised and listed the
# timers: two answers to one question. With no timer noun the question is a
# timer question only when JARVIS's last turn was about a timer, so a print
# or a download "how long is left" is never taken.
_TIME_LEFT_RES = tuple(re.compile(p) for p in (
    # normalize() drops apostrophes: "time's left" -> "times left", "how
    # long's left" -> "longs left" (review 2026-12-11).
    r"^how (?:much time|long)(?:s| is| do i have| have i got| have we got)?"
    r" (?:left|remaining)(?: on (?:that|it|this|that one))?$",
    r"^how (?:much )?(?:time|long)(?:s| is)? left$",
    r"^how much longer(?: is (?:it|that|left))?"
    r"(?: on (?:that|it|this|that one))?$",
    r"^how long (?:until|till|til|before) (?:it|that|this) "
    r"(?:goes off|go off|is done|is up|rings|fires)$",
    r"^what is left on (?:that|it|this)$",
))
_TIMER_TURN_RE = re.compile(
    r"\[ACTION:\s*(?:set_timer|cancel_timer|list_timers)\b"
    r"|\btimer #\d+|\btimers? (?:is|are) running\b|\bno timers\b",
    re.IGNORECASE)


def is_timer_left_followup(text, history) -> bool:
    """True for a whole-utterance "how much time is left (on that)" with no
    timer noun when JARVIS's LAST message in ``history`` was about a timer
    (a set_timer / cancel_timer / list_timers token or a timer read-out).
    Never raises."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        if not any(rx.match(t) for rx in _TIME_LEFT_RES):
            return False
        return bool(_TIMER_TURN_RE.search(_last_said(history)))
    except Exception:
        return False


# ── "set a timer for" with no duration (2026-12-11) ────────────────────────
# Live 13:51 the model answered it with prose plus a stray list_timers ("No
# timers are running, sir"). The only right answer is the question.
_TIMER_ASK_RE = re.compile(
    r"^(?:(?:can|could|would|will) you (?:please )?|i (?:want|need) you to "
    r"|please )?(?:set|start|put on|make)(?: me)? (?:a|an|the|me a|one)? ?"
    r"(?:new )?timer(?: for| on)?$"
    r"|^(?:a )?timer for$")


TIMER_ASK_REPLY = "For how long, sir?"


def is_timer_ask_without_duration(text) -> bool:
    """True for a whole-utterance timer request that names no duration and
    no label: "set a timer", "set a timer for", "can you set a timer".
    Never raises."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        return bool(_TIMER_ASK_RE.match(t))
    except Exception:
        return False


# ── "what alarms do I have" (2026-11-12) ───────────────────────────────────
# The alarm twin of the timer list above: the answer is the alarm store's, so
# a whole-utterance question never reaches the model, which could state what
# is set from memory. Setting / cancelling an alarm never matches, and a
# question that names timers too ("any timers or alarms") is left to the
# model.
_ALARM_N = r"alarms?"
_ALARM_LIST_RES = tuple(re.compile(p) for p in (
    rf"^(?:can you |could you |would you )?(?:list|show|read|tell me|give me|"
    rf"check|read out|read me)(?: me)?(?: all)?(?: of)? (?:my |the |our |any )?"
    rf"(?:active |current |pending )?{_ALARM_N}(?: {_TIMER_STATE_W})?$",
    rf"^(?:what|which) {_ALARM_N} (?:do i have|have i got|are "
    rf"{_TIMER_STATE_W}|is {_TIMER_STATE_W}|do i have {_TIMER_STATE_W})$",
    rf"^(?:do i have|have i got|are there|is there|got) (?:any|an) "
    rf"(?:active |pending )?{_ALARM_N}(?: {_TIMER_STATE_W})?$",
    rf"^any (?:active |pending )?{_ALARM_N}(?: {_TIMER_STATE_W})?$",
    rf"^(?:when|what time) (?:does|will|is) {_TIMER_THE} (?:next )?alarm"
    r"(?: (?:go off|going off|set for|set|ring|due))?$",
    rf"^what (?:time )?is {_TIMER_THE} (?:next )?alarm(?: set for| at)?$",
    rf"^(?:is|are) {_TIMER_THE} {_ALARM_N} (?:still )?(?:set|on)$",
))


def is_alarm_list_request(text) -> bool:
    """True for a whole-utterance "what alarms do I have" / "is my alarm
    set" / "when is my alarm" question. Never raises."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        return any(rx.match(t) for rx in _ALARM_LIST_RES)
    except Exception:
        return False


# ── "what time is it" (2026-10-02) ─────────────────────────────────────────
# Live 10:27:33 "Jarvis, what time is it?" went through the LLM ("One moment,
# sir. [ACTION: get_time]", a second round, ~4 s) while "what day is it" and
# "what time is it in London" never touched it. Not the wake word, the "?" or
# the routing order (normalize peels the first two; the fast paths run before
# any LLM call): no grammar answered the LOCAL time. date_math answers dates
# only and world_clock a named place or zone only. Whole utterance only, so
# "what time is my meeting", "what time does the store open", "what time is it
# there" and a time somewhere else fall through untouched.
_TIME_HERE = r"(?: here| at the moment| currently)?"
_TIME_RES = tuple(re.compile(p + _TIME_HERE) for p in (
    r"what time is it",
    r"what is the (?:(?:current|local|exact) )?time",
    r"what time (?:have you got|do you have)",
    r"(?:do|have) you (?:have|got) the time",
    r"time check",
))
# Shapes that are a time question only after an ask lead ("do you know what
# time it is", "could you tell me the time"): bare, "the time" is a noun.
_TIME_AFTER_ASK_RES = tuple(re.compile(p + _TIME_HERE) for p in (
    r"what time it is",
    r"the (?:(?:current|local|exact) )?time",
))
_DATE_TIME_RE = re.compile(
    r"what is the (?:current )?(?:date and (?:the )?time|time and (?:the )?date)"
    r"|what (?:day and time|time and day) is it")
_TIME_ASK_LEAD_RE = re.compile(
    r"^(?:(?:can|could|would|will) you(?: please)? tell me|"
    r"(?:please )?tell me|do you (?:happen to )?know|"
    r"i (?:want|need|would like|d like) to know|any idea)\b\s*")
_TIME_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                  "Saturday", "Sunday")
_TIME_MONTHS = ("January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November",
                "December")


def _clock_text(t) -> str:
    """ "10:27 AM" (no leading zero), the get_time / world_clock style."""
    h = t.hour % 12 or 12
    return f"{h}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'}"


def local_time_answer(text, now) -> Optional[FastAnswer]:
    """FastAnswer("time", "It's 10:27 AM, sir.") for a whole-utterance
    question about the time HERE asked at ``now`` (a datetime; its own wall
    clock), "It's 10:27 AM on Friday, October 2, 2026, sir." when the date is
    asked too; None for anything else. Never raises."""
    try:
        import datetime as _dt
        if not isinstance(now, _dt.datetime) or not isinstance(text, str):
            return None
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        if not t or len(t) > 80:
            return None
        asked = False
        m = _TIME_ASK_LEAD_RE.match(t)
        if m:
            t, asked = t[m.end():].strip(), True
        clock = _clock_text(now)
        if _DATE_TIME_RE.fullmatch(t):
            day = (f"{_TIME_WEEKDAYS[now.weekday()]}, "
                   f"{_TIME_MONTHS[now.month - 1]} {now.day}, {now.year}")
            return FastAnswer("time", f"It's {clock} on {day}, sir.")
        res = _TIME_RES + (_TIME_AFTER_ASK_RES if asked else ())
        if any(rx.fullmatch(t) for rx in res):
            return FastAnswer("time", f"It's {clock}, sir.")
    except Exception:
        return None
    return None


# ── "what can you do" (v3.0.6) ─────────────────────────────────────────────
# Live 2026-10-28 18:02 "What can you do for me?" -> the model's own "I can
# manage your schedule, control your smart home, monitor your systems ... I'm
# also quite proficient at keeping track of your timers and emails" (4.4 s to
# first word, a list the model made up on the spot and nothing checked). The answer is
# a fixed overview of REAL skills, each phrase kept only while an action that
# backs it is registered. Whole utterance only: "what can you do about the
# noise" / "what can you do with this file" are requests and fall through.
_CAPS_YOU = r"(?:you|jarvis)"
_CAPABILITY_RES = tuple(re.compile(p) for p in (
    rf"(?:so |and |ok |okay )?what (?:all |else |exactly |kind of things |"
    rf"sort of things |things )?can {_CAPS_YOU} (?:do|help (?:me )?with)"
    rf"(?: for me| for us)?(?: exactly| then| now)?",
    r"what (?:are|is) (?:all )?(?:of )?your (?:capabilities|skills|"
    r"abilities|features)",
    rf"what are {_CAPS_YOU} capable of",
    rf"(?:tell me |remind me )?what {_CAPS_YOU} can do",
    rf"what do {_CAPS_YOU} do",
))
# (phrase, the action names any one of which makes it true), in speaking
# order. Every name is a real registration (bobert_companion.ACTIONS / the
# skills' register()) as of v3.0.5.
_CAPABILITY_PARTS = (
    ("set timers and reminders", ("set_timer", "schedule_once",
                                  "add_reminder")),
    ("tell you the weather", ("weather_briefing",)),
    ("read your calendar", ("calendar_today", "ms_graph_calendar")),
    ("sort and draft your email", ("categorize_inbox", "email_briefing",
                                   "draft_reply")),
    ("play music and YouTube", ("play_music", "youtube_play")),
    ("run the smart-home lights and plugs", ("control_smart_home",
                                             "smart_home_control")),
    ("keep an eye on the 3D printer", ("check_print",)),
    # Review F9: one phrase per backing. The first cut joined "this PC and the
    # home server" / "your screen or through the cameras" and kept the whole
    # phrase on ANY one action, so system_pulse alone claimed the home server
    # and see_screen alone claimed the cameras.
    ("check this PC", ("system_pulse", "check_system")),
    ("check on the home server", ("server_status",)),
    ("look at your screen", ("see_screen", "local_describe_screen")),
    ("look through the cameras", ("look_around",)),
    ("search the web and your own files", ("web_search", "search_my_files")),
    ("pass a note to Claude", ("note_for_claude",)),
)


def _server_configured() -> bool:
    """Is a home server set up to be watched (core.config.SERVER_WATCH_HOST,
    the same value skills.server_watch.host() reads)? server_status is
    registered on every install and, with no host, only answers "I'm not
    watching a server yet" - so registration does not back the phrase.
    False on any error. Never raises."""
    try:
        from core import config as _cfg
        h = str(getattr(_cfg, "SERVER_WATCH_HOST", "") or "").strip()
        return bool(re.match(r"^[A-Za-z0-9._:-]+$", h))
    except Exception:
        return False


def _loaded_skill(name: str):
    """A loaded skill module (the loader's "skill_<name>", else an imported
    "skills.<name>"), or None. sys.modules only: no import. Never raises."""
    try:
        import sys as _sys
        for key in (f"skill_{name}", f"skills.{name}"):
            mod = _sys.modules.get(key)
            if mod is not None:
                return mod
    except Exception:
        pass
    return None


def _microsoft_signed_in() -> bool:
    """A Microsoft sign-in is saved on this PC (the loaded ms_graph skill's
    has_saved_sign_in: its token file or MSAL cache, file checks only).
    Live 2026-11-17 00:23:25 "what can you do" offered "read your calendar"
    and "sort and draft your email" because calendar_today and the email
    actions are REGISTERED on every install, with neither a Microsoft nor a
    Gmail sign-in on disk, so every such ask then failed. False on any
    error. Never raises."""
    try:
        fn = getattr(_loaded_skill("ms_graph"), "has_saved_sign_in", None)
        return bool(fn()) if callable(fn) else False
    except Exception:
        return False


def _email_connected() -> bool:
    """A mailbox the email actions can read: the loaded email_triage skill's
    Gmail token on disk (GMAIL_TOKEN_FILE, written by its --auth-gmail), or
    a Microsoft sign-in (its Outlook backend is Microsoft Graph). Never
    raises."""
    try:
        path = getattr(_loaded_skill("email_triage"), "GMAIL_TOKEN_FILE", "")
        if isinstance(path, str) and path:
            import os as _os
            if _os.path.isfile(path):
                return True
    except Exception:
        pass
    return _microsoft_signed_in()


# Phrases that need more than a registered action: phrase -> a zero-argument
# check, consulted only when `available` is given (None = the fixed shipped
# overview, which has no live setup to ask). A gated phrase that is False
# drops out of the short overview, its "the rest" list and the full one.
_CAPABILITY_GATES = {
    "check on the home server": _server_configured,
    "read your calendar": _microsoft_signed_in,
    "sort and draft your email": _email_connected,
}


def _capability_backed(phrase, names, available) -> bool:
    if available is None:
        return True
    if not any(n in available for n in names):
        return False
    gate = _CAPABILITY_GATES.get(phrase)
    return True if gate is None else bool(gate())


def is_capability_question(text) -> bool:
    """True for a whole-utterance "what can you do (for me)" question. Never
    raises."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        return len(t) <= 60 and any(rx.fullmatch(t) for rx in _CAPABILITY_RES)
    except Exception:
        return False


def _registered_actions():
    """The live monolith's action names, or None when it is not loaded (then
    the whole fixed overview is used). Reads sys.modules only - the same
    module object core.actions._bc() imports; no import, no I/O. Never
    raises."""
    try:
        import sys as _sys
        acts = getattr(_sys.modules.get("bobert_companion"), "ACTIONS", None)
        return set(acts) if isinstance(acts, dict) and acts else None
    except Exception:
        return None


def capability_reply(available=None) -> str:
    """One spoken overview of what JARVIS really does. ``available`` is the
    set of registered action names (None = all of _CAPABILITY_PARTS, the
    shipped setup); a phrase none of whose actions is registered is left
    out. Never raises."""
    try:
        parts = [phrase for phrase, names in _CAPABILITY_PARTS
                 if _capability_backed(phrase, names, available)]
    except Exception:
        parts = [phrase for phrase, _ in _CAPABILITY_PARTS]
    if not parts:
        return ("I can answer questions and run what you ask for by name, "
                "sir.")
    return (f"Quite a bit, sir: I can {_spoken_list(parts)}. Ask for any of "
            f"it by name.")


def _spoken_list(parts) -> str:
    """ "a", "a, and b", "a, b, and c" (the v3.0.6 overview's own join).
    Pure."""
    parts = list(parts)
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


# ── the short overview (v3.0.8 H2) ─────────────────────────────────────────
# Live 2026-10-28 19:47 the overview above was spoken with every backed skill
# (about 20 items). With CAPABILITIES_SHORT_OVERVIEW on (core/config.py,
# default True) "what can you do" says the CAPABILITY_SHORT_MAX most useful
# backed skills (_CAPABILITY_TOP order, topped up from the rest) and ends on
# CAPABILITY_MORE_OFFER; a yes to it, or "what else can you do" right after
# it, gives the rest (capability_rest_reply). Off: the full overview.
CAPABILITY_SHORT_MAX = 7
CAPABILITY_MORE_OFFER = "Want the full list, sir?"
_CAPABILITY_TOP = (
    "set timers and reminders", "tell you the weather",
    "read your calendar", "sort and draft your email",
    "play music and YouTube", "run the smart-home lights and plugs",
    "search the web and your own files",
)
_CAPABILITY_REST_END = "That's the lot, sir: ask for any of it by name."
_ELSE_RE = re.compile(r"\belse\b")
# "the full list", "go on", "tell me more" answer the offer like a yes.
_MORE_RES = tuple(re.compile(p) for p in (
    r"(?:yes |yeah |sure |ok |okay |please )*(?:give me |read me |tell me |"
    r"let s hear |let me hear |go through )?(?:the )?(?:full|whole|rest of the)"
    r" list(?: please)?",
    r"(?:yes |yeah |sure |ok |okay )*(?:go on|go ahead|tell me more|"
    r"go for it|let s hear (?:it|them|the rest)|the rest|all of (?:it|them)|"
    r"what else)(?: please)?",
))


def _short_overview_enabled() -> bool:
    """core.config.CAPABILITIES_SHORT_OVERVIEW, read live (default True).
    Never raises."""
    try:
        from core import config as _cfg
        return bool(getattr(_cfg, "CAPABILITIES_SHORT_OVERVIEW", True))
    except Exception:
        return True


def _backed_parts(available) -> list:
    try:
        return [phrase for phrase, names in _CAPABILITY_PARTS
                if _capability_backed(phrase, names, available)]
    except Exception:
        return [phrase for phrase, _ in _CAPABILITY_PARTS]


def _short_split(available) -> tuple:
    """(said first, the rest) for the short overview. Pure but for the
    capability gates. Never raises."""
    parts = _backed_parts(available)
    top = [p for p in _CAPABILITY_TOP if p in parts]
    for p in parts:
        if len(top) >= CAPABILITY_SHORT_MAX:
            break
        if p not in top:
            top.append(p)
    top = top[:CAPABILITY_SHORT_MAX]
    # Speaking order: the overview's own order.
    first = [p for p in parts if p in top]
    rest = [p for p in parts if p not in top]
    # One left over is said at once rather than offered (8 is still short).
    if len(rest) == 1:
        first, rest = parts, []
    return first, rest


def capability_short_reply(available=None) -> str:
    """The short spoken overview: the most useful backed skills and, when
    more are left, CAPABILITY_MORE_OFFER. Never raises."""
    try:
        first, rest = _short_split(available)
        if not first:
            return capability_reply(available)
        if not rest:
            return capability_reply(available)
        return (f"Quite a bit, sir: I can {_spoken_list(first)}. "
                f"{CAPABILITY_MORE_OFFER}")
    except Exception:
        return capability_reply(available)


def capability_rest_reply(available=None) -> str:
    """The rest of the overview, after the short one. Never raises."""
    try:
        _first, rest = _short_split(available)
        if not rest:
            return capability_reply(available)
        return f"I can also {_spoken_list(rest)}. {_CAPABILITY_REST_END}"
    except Exception:
        return capability_reply(available)


def _last_said(history) -> str:
    """The content of the last message in ``history`` when it is JARVIS's
    (role "assistant"), else "". Never raises."""
    try:
        last = list(history or ())[-1]
        if isinstance(last, dict) and last.get("role") == "assistant":
            return str(last.get("content") or "").strip()
    except Exception:
        pass
    return ""


# ── "and london" / "what about new years" after a clock answer (v3.0.36) ──
# Live 2026-12-11: "what about new years" right after the Christmas
# countdown went to the brain ("New Year's Eve is in 17 days" - it was 20,
# with a leaked tag), and "and london" after "what time is it in tokyo" got
# invented minutes (10:47 PM at 10:42 PM). A short "and X" / "what about X"
# right after a clock or date question that a fast path answered is the
# same question about X, answered by the same grammar - or the brain, when
# that grammar does not know X.
_FOLLOWUP_RE = re.compile(
    r"^(?:(?:and|so|ok|okay|jarvis)\s+)*(?:what about|how about|and|what of)"
    r"(?:\s+(?:in|for|at))?\s+(?P<x>[a-z0-9][a-z0-9 ]{0,40}?)$")


def _last_user_said(history) -> str:
    """The owner's previous line: the last "user" message in ``history``
    when JARVIS answered it (the message after it is his). "" otherwise."""
    try:
        rows = [r for r in list(history or ()) if isinstance(r, dict)]
        if len(rows) < 2 or rows[-1].get("role") != "assistant":
            return ""
        if rows[-2].get("role") != "user":
            return ""
        return str(rows[-2].get("content") or "").strip()
    except Exception:
        return ""


def clock_followup_answer(text, history, now) -> Optional[FastAnswer]:
    """The answer to a short follow-up ("and london", "what about new
    years") about the clock / date question he asked last, or None.
    Never raises."""
    try:
        if now is None or not isinstance(text, str):
            return None
        raw = re.sub(r"[\"?!.,;:()\[\]]+", " ", text.lower())
        raw = re.sub(r"\s+", " ", raw.replace("'", "").replace("’", "")).strip()
        m = _FOLLOWUP_RE.fullmatch(raw)
        if not m:
            return None
        x = m.group("x").strip()
        if not x or len(x.split()) > 5:
            return None
        prev = _last_user_said(history)
        if not prev:
            return None
        asks = []
        clock = world_clock.answer(prev, now)
        if clock is not None:
            asks = ([f"what is the time difference between here and {x}"]
                    if clock.kind == "world-clock-offset"
                    else [f"what time is it in {x}"])
        else:
            got = date_math.answer(prev, now)
            if got is None:
                return None
            if got.kind in ("days-until", "time-until"):
                asks = [f"how long until {x}"]
            elif got.kind == "date-of":
                asks = [f"what day is {x}", f"what date is {x}"]
        for ask in asks:
            hit = world_clock.answer(ask, now)
            if hit is not None:
                return FastAnswer(hit.kind, hit.reply)
            hit = date_math.answer(ask, now)
            if hit is not None:
                return FastAnswer(hit.kind, hit.reply)
    except Exception:
        return None
    return None


def capability_followup_answer(text, history, available=None):
    """The rest of the overview when ``text`` answers the short overview JARVIS
    just said (the last message of ``history`` ends on CAPABILITY_MORE_OFFER):
    a clear yes, "the full list", "go on", or "what else can you do". None
    otherwise. Never raises."""
    try:
        if not isinstance(text, str) or not text.strip():
            return None
        if not _last_said(history).endswith(CAPABILITY_MORE_OFFER):
            return None
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        t = re.sub(r"[^a-z0-9 ]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        asked = (any(rx.fullmatch(t) for rx in _MORE_RES)
                 or (is_capability_question(text)
                     and bool(_ELSE_RE.search(t))))
        if not asked:
            try:
                from core import yes_no as _yes_no
                asked = _yes_no.classify_reply(text) == "yes"
            except Exception:
                asked = False
        return capability_rest_reply(available) if asked else None
    except Exception:
        return None


# ── "why is the RAM so high" (v3.0.7) ──────────────────────────────────────
# Live 2026-10-28 18:53 "Why is the RAM so high?" at 82 % (under the pulse's
# 88 % abnormal mark) went through the model to system_pulse, which takes no
# argument from it, and came back opening with the all-nominal line - the
# question unanswered at the front. An explicit memory question now gets the LOADED system_pulse
# skill's memory_answer: the percent, the biggest memory users, and "that's
# me thinking" for JARVIS's own GPU load. Whole utterance only, and only the
# PC's RAM: "why is your memory so bad", "clear your memory", "what's in your
# memory" and video / GPU memory never match. The one fast path that reads
# live state (the pulse's cached reading + one process-table snapshot,
# ~6 ms); no skill loaded / SYSTEM_PULSE_MEMORY_ANSWER off -> no match.
_MEM_WORD = r"(?:ram|memory|system memory)(?: usage| use)?"
_MEM_DET = (r"(?:(?:the|my|our|this|all the|all my)"
            r"(?: (?:pcs|computers|systems|machines))? )?")
_MEM_HIGH = (r"(?:(?:so|this|that|really|still|getting|running|always|way) )*"
             r"(?:high|full|maxed(?: out)?|tight|through the roof|"
             r"at \d{1,3}(?: percent)?)(?: right)?(?: at the moment)?")
_MEM_VERB = (r"(?:using(?: up)?|eating(?: up)?|hogging|taking(?: up)?|"
             r"chewing(?: up| through)?|filling(?: up)?|holding|consuming|"
             r"gobbling(?: up)?|sucking up|soaking up)")
_MEM_WHO = (r"(?:what|who|(?:what|which) (?:apps?|programs?|processes?|"
            r"applications?|things?))")
_MEM_HOW_MUCH = r"(?:all |so much |the most |most |up |all of |most of )?"
_MEMORY_Q_RES = tuple(re.compile(p) for p in (
    rf"why(?:s| is)? {_MEM_DET}{_MEM_WORD} {_MEM_HIGH}",
    rf"why (?:am i|are we|is (?:the |my |this )?(?:pc|computer|system|machine)"
    rf"|is it) using so much {_MEM_WORD}",
    rf"why is so much {_MEM_WORD} (?:being used|used|in use)",
    rf"{_MEM_WHO} (?:is |are )?{_MEM_VERB} {_MEM_HOW_MUCH}{_MEM_DET}"
    rf"{_MEM_WORD}",
    r"what (?:is|are) (?:the )?(?:biggest|top) (?:memory|ram) "
    r"(?:users?|hogs?|eaters?)",
))


def is_memory_question(text) -> bool:
    """True for a whole-utterance question about why this PC's RAM is high
    or what is using it. Never raises."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        return len(t) <= 80 and any(rx.fullmatch(t) for rx in _MEMORY_Q_RES)
    except Exception:
        return False


# ── "clear the RAM" (2026-11-17) ───────────────────────────────────────────
# Live 2026-11-16 12:11:36 "Jarvis, try to clear the ram." -> the model
# invented [ACTION: clear_ram] (no such action; the autocorrector found
# nothing) and then told him it lacked "the permissions to reach into the
# system core". The loaded system_pulse skill's free_memory_answer is the
# honest answer: the reading, the biggest users, and an offer to close one he
# names. Whole utterance only. "Clear" + plain "memory" is JARVIS's own
# memory as often as the PC's ("clear your memory", "clear the memory"), so
# only RAM, or a free / free-up verb, matches.
_FREE_LEAD = (r"(?:(?:can|could|would) you |try to |try and |i need you to |"
              r"i want you to |go ahead and |lets |let us |just )*")
_FREE_TAIL = (r"(?: up)?(?: (?:on|for) (?:the|my|this) "
              r"(?:pc|computer|system|machine))?(?: a bit| some)?")
_FREE_MEMORY_RES = tuple(re.compile(p) for p in (
    rf"{_FREE_LEAD}(?:clear|clean|flush|empty|purge|free|release|reduce|"
    rf"lower|trim|optimi[sz]e)(?: up| out)? (?:some |the |my |up |of )*"
    rf"(?:ram|system memory)(?: usage| use)?{_FREE_TAIL}",
    rf"{_FREE_LEAD}(?:free|release)(?: up)? (?:some |the |my |up )*memory"
    rf"(?: usage| use)?{_FREE_TAIL}",
    rf"{_FREE_LEAD}(?:make|get) (?:some )?(?:more )?(?:ram|memory) "
    rf"(?:free|available)(?: on (?:the|my|this) (?:pc|computer))?",
))


def is_free_memory_request(text) -> bool:
    """True for a whole-utterance ask to clear / free this PC's RAM. Never
    raises."""
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        return len(t) <= 80 and any(rx.fullmatch(t) for rx in _FREE_MEMORY_RES)
    except Exception:
        return False


def free_memory_reply(text) -> Optional[str]:
    """The loaded system_pulse skill's free_memory_answer(text), or None
    when the skill is not loaded or has no answer. Never raises."""
    try:
        import sys as _sys
        fn = getattr(_sys.modules.get("skill_system_pulse"),
                     "free_memory_answer", None)
        if not callable(fn):
            return None
        reply = fn(text)
        reply = reply.strip() if isinstance(reply, str) else ""
        return reply or None
    except Exception:
        return None


def memory_users_reply(text) -> Optional[str]:
    """The loaded system_pulse skill's memory_answer(text) (sys.modules
    "skill_system_pulse", as skills/system_monitor reads it), or None when
    the skill is not loaded or has no answer (setting off, no reading).
    Never raises."""
    try:
        import sys as _sys
        fn = getattr(_sys.modules.get("skill_system_pulse"), "memory_answer",
                     None)
        if not callable(fn):
            return None
        reply = fn(text)
        reply = reply.strip() if isinstance(reply, str) else ""
        return reply or None
    except Exception:
        return None


# ── JARVIS's own fact list (2026-12-11 live daily test) ────────────────────
# "is your memory full" got "I don't have a capacity limit for my memory" -
# wrong: the fact list holds at most MAX_FACTS and the oldest drop off when
# it is full. "Which of those is the most recent thing you learned" got a
# flat "no way to check" - the list is stored oldest first, so the newest is
# simply the last. Both are read from the real list; the cap POLICY (warn,
# raise, merge) is a separate, parked decision, so this only says the truth.
_MEM_SELF = (r"(?:your (?:memory|fact list|facts|memory bank|long term memory)"
             r"|the (?:fact list|memory bank))")
_MEMORY_CAPACITY_RES = tuple(re.compile(p) for p in (
    rf"(?:is|are) {_MEM_SELF} (?:full|nearly full|almost full|maxed out|"
    rf"at (?:the |its )?(?:limit|capacity|max))(?: yet)?",
    rf"how full is {_MEM_SELF}",
    r"(?:do|does) (?:you|your memory) have a (?:memory )?(?:limit|cap|"
    r"capacity|maximum)",
    r"is there a (?:limit|cap|maximum) (?:to|on) (?:your memory|how much you "
    r"can remember|how many facts you (?:can )?(?:keep|hold|store|remember))",
    r"how many (?:facts|things) (?:can you|do you) (?:remember|hold|keep|"
    r"store|know)(?: about me)?",
    r"how (?:much|many things) can you remember",
    rf"how much (?:room|space) (?:is )?(?:left )?in {_MEM_SELF}",
    r"(?:is|are) you(?:r memory)? running out of (?:memory|room|space)",
))
_MEMORY_NEWEST_RES = tuple(re.compile(p) for p in (
    r"(?:(?:which|what) (?:of (?:those|these|them) )?(?:is|was|is the|was "
    r"the) |what is |whats )?(?:the )?(?:most recent|latest|newest|last) "
    r"(?:thing|fact|one|thing that) (?:you (?:have |ve )?"
    r"(?:learned|learnt|picked up|found out|remembered|stored))"
    r"(?: about me)?(?: of (?:those|these|them))?",
    r"what (?:did|have) you (?:learn|learned|learnt) (?:about me )?"
    r"(?:most recently|last)",
    r"which of (?:those|these|them) (?:did you learn|is) (?:the )?"
    r"(?:most recent(?:ly)?|latest|newest|last)",
))


def is_memory_capacity_question(text) -> bool:
    """"Is your memory full?" and kin - JARVIS's own fact list, not the
    PC's RAM. Whole utterance. Never raises."""
    try:
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        return bool(t) and len(t) <= 90 and any(
            rx.fullmatch(t) for rx in _MEMORY_CAPACITY_RES)
    except Exception:
        return False


def is_newest_fact_question(text) -> bool:
    """"What's the most recent thing you learned (about me)?" / "which of
    those is the most recent thing you learned". Whole utterance. Never
    raises."""
    try:
        t = re.sub(r"\s+", " ", normalize(text)).strip()
        return bool(t) and len(t) <= 90 and any(
            rx.fullmatch(t) for rx in _MEMORY_NEWEST_RES)
    except Exception:
        return False


def _fact_list(memory_facts):
    """The fact list from ``memory_facts`` (a list, or a callable returning
    one; None = unknown). None when unknown or unreadable. Never raises."""
    try:
        got = memory_facts() if callable(memory_facts) else memory_facts
        if not isinstance(got, (list, tuple)):
            return None
        return [str(f).strip() for f in got
                if isinstance(f, str) and f.strip()]
    except Exception:
        return None


def memory_capacity_reply(facts, max_facts) -> Optional[str]:
    """The truthful count-and-cap line, or None when either is unknown."""
    try:
        cap = int(max_facts)
    except (TypeError, ValueError):
        return None
    if facts is None or cap <= 0:
        return None
    n = len(facts)
    head = (f"I'm holding {n} fact{'s' if n != 1 else ''} about you, sir, "
            f"out of a maximum of {cap}.")
    if n >= cap:
        return (head + " It's full: each new fact pushes the oldest one "
                "out.")
    return (head + f" Room for {cap - n} more before the oldest start "
            f"dropping off.")


def newest_fact_reply(facts) -> Optional[str]:
    """The newest stored fact (the list is kept oldest first), or None when
    the list is unknown."""
    if facts is None:
        return None
    if not facts:
        return "I haven't stored any facts about you yet, sir."
    newest = facts[-1].rstrip(" .")
    return f"The most recent thing I learned, sir: {newest}."


def match(text, *, now=None, history=(), owner_name="",
          session_turns=None, session_start_lost=False,
          memory_facts=None, max_facts=None
          ) -> Optional[FastAnswer]:
    """A deterministic answer for ``text``, or None to let the LLM answer.

    ``now`` is the local datetime the date and world-clock questions are
    answered from (None skips them; a naive one is this machine's local
    time), ``history`` is conversation_history WITHOUT the current turn,
    ``owner_name`` the configured USER_NAME ("" = unknown), ``session_turns``
    this session's opening owner utterances, oldest first (None = unknown:
    "what was the first thing I asked" then falls through),
    ``session_start_lost`` True when the start of the session is no longer
    on record (see first_utterance_reply). ``memory_facts`` is JARVIS's
    stored fact list, oldest first (or a callable returning it, read only
    when a memory question matches; None = unknown, those questions fall
    through) and ``max_facts`` its cap (MAX_FACTS). Never raises."""
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        if is_memory_capacity_question(text):
            reply = memory_capacity_reply(_fact_list(memory_facts), max_facts)
            if reply:
                return FastAnswer("memory-capacity", reply)
        if is_newest_fact_question(text):
            reply = newest_fact_reply(_fact_list(memory_facts))
            if reply:
                return FastAnswer("memory-newest", reply)
        if is_name_question(text):
            reply = name_reply(owner_name)
            return FastAnswer("owner-name", reply) if reply else None
        if is_identity_question(text):
            reply = identity_reply(text, owner_name)
            return FastAnswer("owner-identity", reply) if reply else None
        if is_self_identity_question(text):
            return FastAnswer("self-identity", SELF_IDENTITY_REPLY)
        if recall_verb(text):
            return FastAnswer("last-utterance",
                              last_utterance_reply(text, history))
        if first_recall_verb(text):
            if not isinstance(session_turns, (list, tuple)):
                return None
            return FastAnswer("first-utterance",
                              first_utterance_reply(
                                  text, session_turns, history,
                                  start_lost=session_start_lost is True))
        # A trailed-off ask (2026-12-11): after both recall grammars, so
        # "what did I just ask you" keeps its own answer.
        if is_trailing_off(text):
            return FastAnswer("trail-off", TRAIL_OFF_REPLY)
        if _short_overview_enabled():
            more = capability_followup_answer(text, history,
                                              _registered_actions())
            if more:
                return FastAnswer("capabilities-more", more)
        if is_capability_question(text):
            if _short_overview_enabled():
                return FastAnswer("capabilities", capability_short_reply(
                    _registered_actions()))
            return FastAnswer("capabilities",
                              capability_reply(_registered_actions()))
        if is_memory_question(text):
            reply = memory_users_reply(text)
            if reply:
                return FastAnswer("memory-users", reply)
        if is_free_memory_request(text):
            reply = free_memory_reply(text)
            if reply:
                return FastAnswer("memory-free", reply)
        if now is not None:
            clock = world_clock.answer(text, now)
            if clock is not None:
                return FastAnswer(clock.kind, clock.reply)
            # The time HERE (2026-10-02): after the world clock, so a place
            # or zone keeps its own answer.
            here = local_time_answer(text, now)
            if here is not None:
                return here
            got = date_math.answer(text, now)
            if got is not None:
                return FastAnswer(got.kind, got.reply)
            follow = clock_followup_answer(text, history, now)
            if follow is not None:
                return follow
        # "set a timer for" with no duration (2026-12-11): ask, nothing
        # else. The turn is recorded, so his "3 minutes" next reaches the
        # model with the question in context.
        if is_timer_ask_without_duration(text):
            return FastAnswer("timer-ask-duration", TIMER_ASK_REPLY)
        # After the date grammars (a date question keeps its own answer);
        # needs no clock.
        calc = spoken_math.answer(text)
        if calc is not None:
            return FastAnswer("arithmetic", calc.reply)
        # 2026-12-11 (live daily test): "add that to 84" on the last answer,
        # "15 percent of 84", usable hosts in a /22, "is 1447 prime" - each
        # guessed by the brain before, now exact.
        got = spoken_math.followup_answer(text, history)
        if got is not None:
            return FastAnswer("arithmetic-followup", got.reply)
        got = spoken_math.percent_answer(text)
        if got is not None:
            return FastAnswer("percent", got.reply)
        got = spoken_math.subnet_answer(text)
        if got is not None:
            return FastAnswer("subnet-hosts", got.reply)
        got = spoken_math.prime_answer(text)
        if got is not None:
            return FastAnswer("prime", got.reply)
    except Exception:
        return None
    return None
