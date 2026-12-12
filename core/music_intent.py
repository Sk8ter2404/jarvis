"""core/music_intent.py - what kind of music request a phrase is (Phase A).

Pure: no I/O, never raises. ``parse(text)`` returns a ``MusicIntent`` or None.

WHY (live 2026-12-11)
=====================
  * "play some lofi music" was searched as a song TITLE and played a
    two-minute track literally named "Lofi" (LIVE 88); "play some jazz" did
    the same. A mood is a mix / station, never a song.
  * "start up my gym playlist" found no playlist and played one unrelated
    pop single (LIVE 117); "play some skrillex on shuffle" looked for a
    playlist named after the artist (LIVE 113). A "my X playlist" request is
    NEVER downgraded to a song: until playlists are hooked up, it gets an
    honest line.
  * "like this song" fired previous_song (LIVE 111); "play something like
    this" ran a Google search on the literal words (LIVE 112).

Kinds:
  song | artist | album | my_playlist | library_shuffle | mood | transport |
  like | similar
None = not a music request this parser claims (watch / video / episode
words, an app or game launch, an empty phrase): the caller keeps its path.
"""
from __future__ import annotations

import re
from typing import NamedTuple, Optional


class MusicIntent(NamedTuple):
    kind: str
    query: str          # what to search / play ("" for transport / like)
    artist: str = ""    # an artist filter ("X by Y")
    mood: str = ""      # the lexicon word for a mood
    shuffle: bool = False


# Mood / genre / activity words that mean "a mix of that", not a title.
MOOD_WORDS = (
    "lofi", "lo-fi", "lo fi", "chill", "chillhop", "jazz", "smooth jazz",
    "study", "focus", "sleep", "relaxing", "relax", "ambient", "workout",
    "gym", "running", "party", "classical", "piano", "acoustic", "blues",
    "country", "rock", "classic rock", "hard rock", "metal", "pop", "hip hop",
    "hip-hop", "rap", "r&b", "rnb", "soul", "funk", "disco", "edm",
    "dubstep", "house", "techno", "trance", "reggae", "indie", "folk",
    "christmas", "holiday", "halloween", "80s", "90s", "70s", "60s", "2000s",
    "eighties", "nineties", "seventies", "synthwave", "lounge", "coffee shop",
    "rainy day", "background", "happy", "sad", "upbeat", "mellow",
    "instrumental", "gaming", "motivational", "summer", "road trip",
)
_MOOD_ALT = "|".join(sorted((re.escape(w) for w in MOOD_WORDS),
                            key=len, reverse=True))
_MOOD_TAIL = r"(?:music|vibes?|beats|radio|mix|station|tunes|songs|playlist)"

_LEAD_RE = re.compile(
    r"^(?:(?:hey\s+)?jarvis\W*)?(?:(?:can|could|would)\s+you\s+|please\s+|"
    r"(?:go\s+ahead\s+and\s+)|(?:i\s+(?:want|wanna|would\s+like)\s+to\s+"
    r"(?:hear|listen\s+to)\s+))*", re.I)
_PLAY_RE = re.compile(
    r"^(?:play|put\s+on|start(?:\s+up)?|queue(?:\s+up)?|throw\s+on|"
    r"shuffle|listen\s+to|blast)\b\s*", re.I)
_TAIL_RE = re.compile(
    r"\s*(?:on\s+(?:apple\s+music|youtube(?:\s+music)?|yt\s+music|spotify)"
    r"|for\s+me|please|sir|now|jarvis)\s*$", re.I)
_SERVICE_RE = re.compile(
    r"\bon\s+(apple\s+music|youtube\s+music|yt\s+music|youtube|spotify)\b",
    re.I)
_VIDEO_RE = re.compile(
    r"\b(?:watch|video|videos|episode|episodes|movie|film|show|trailer|"
    r"season|full\s*screen|stream(?:er|ing)?\s+of)\b", re.I)
_SHUFFLE_RE = re.compile(r"\b(?:on\s+)?shuffle(?:d)?\b|\bshuffling\b", re.I)
_LIKE_RE = re.compile(
    r"^(?:i\s+)?(?:like|love|favou?rite|heart|thumbs\s+up)\s+"
    r"(?:this|that|the)\s+(?:song|track|tune|one)\b"
    r"|^(?:add|save)\s+(?:this|that|the)\s+(?:song|track)\s+to\s+"
    r"(?:my\s+)?(?:favou?rites|liked|library|likes)\b", re.I)
_SIMILAR_RE = re.compile(
    r"^(?:play\s+)?(?:something|some\s+(?:more\s+)?(?:stuff|music|songs?)|"
    r"more(?:\s+songs?)?|songs?|music)\s+(?:just\s+)?like\s+"
    r"(?:this|that|it|the\s+current\s+(?:song|track))\b", re.I)
_TRANSPORT_RE = re.compile(
    r"^(?:pause|resume|stop|skip|next|previous|go\s+back|unpause)"
    r"(?:\s+(?:it|this|that|the\s+(?:music|song|track)))?$", re.I)
_MY_PLAYLIST_RE = re.compile(
    r"^my\s+(?P<name>.+?)\s+(?:playlist|play\s+list)$"
    r"|^(?:my\s+)?(?:playlist|play\s+list)\s+(?:called\s+|named\s+)?"
    r"(?P<name2>.+)$"
    r"|^my\s+(?P<name3>.+?)\s+mix$", re.I)
_LIBRARY_RE = re.compile(
    r"^(?:my\s+)(?:music|library|songs|music\s+library|whole\s+library|"
    r"liked\s+songs)$", re.I)
_THE_SONG_RE = re.compile(r"^the\s+(?:song|track)\s+(?P<q>.+)$", re.I)
_THE_ALBUM_RE = re.compile(r"^the\s+album\s+(?P<q>.+)$", re.I)
_BY_RE = re.compile(r"^(?P<q>.+?)\s+by\s+(?P<a>.+)$", re.I)
_MOOD_FULL_RE = re.compile(
    rf"^(?:some(?:\s+more)?\s+|a\s+(?:little\s+)?(?:bit\s+of\s+)?|"
    rf"(?:a|the)\s+)?(?P<m>{_MOOD_ALT})(?:\s+{_MOOD_TAIL})?$", re.I)
_SOME_RE = re.compile(r"^some\s+(?P<q>.+)$", re.I)


def _clean(text: str) -> str:
    t = " ".join(str(text or "").replace("’", "'").split())
    return t.strip(" .,!?\"'")


def service_named(text) -> str:
    """'apple_music' | 'youtube_music' | 'youtube' | 'spotify' | '' - the
    service his words name ("... on spotify"). Never raises."""
    try:
        m = _SERVICE_RE.search(str(text or ""))
        if not m:
            return ""
        s = " ".join(m.group(1).lower().split())
        return {"apple music": "apple_music", "youtube music": "youtube_music",
                "yt music": "youtube_music", "youtube": "youtube",
                "spotify": "spotify"}.get(s, "")
    except Exception:
        return ""


def mood_query(mood: str) -> str:
    """The search that plays a MIX for ``mood``: "lofi" -> "lofi music mix".
    Never raises."""
    m = _clean(mood).lower()
    if not m:
        return ""
    if m in ("lo-fi", "lo fi"):
        m = "lofi"
    return f"{m} music mix"


def parse(text, *, have_play_verb: Optional[bool] = None) -> Optional[MusicIntent]:
    """The music intent in ``text`` (his words or a play_* argument).
    ``have_play_verb`` False = ``text`` is already an argument (no "play"
    needed). Never raises (None)."""
    try:
        raw = _clean(text)
        if not raw:
            return None
        low = raw.lower()
        if _LIKE_RE.search(low):
            return MusicIntent("like", "")
        if _SIMILAR_RE.search(low):
            return MusicIntent("similar", "")
        body = _LEAD_RE.sub("", raw).strip()
        verb = _PLAY_RE.match(body)
        if verb:
            body = body[verb.end():]
        elif have_play_verb:
            return None
        # "shuffle skrillex": the verb itself asks for shuffle.
        shuffle = bool(_SHUFFLE_RE.search(body)) or bool(
            verb and verb.group(0).lower().startswith("shuffle"))
        body = _SHUFFLE_RE.sub(" ", body)
        for _ in range(3):
            body = _TAIL_RE.sub("", " ".join(body.split())).strip(" ,.")
        if not body:
            return None
        if _VIDEO_RE.search(body):
            return None
        if _TRANSPORT_RE.match(body):
            return MusicIntent("transport", body.lower())
        if _LIBRARY_RE.match(body):
            return MusicIntent("library_shuffle", "", shuffle=True)
        m = _MY_PLAYLIST_RE.match(body)
        if m:
            name = _clean(m.group("name") or m.group("name2")
                          or m.group("name3") or "")
            name = re.sub(r"^(?:my|the)\s+", "", name, flags=re.I)
            if name:
                return MusicIntent("my_playlist", name, shuffle=shuffle)
        m = _THE_SONG_RE.match(body)
        if m:
            q = _clean(m.group("q"))
            b = _BY_RE.match(q)
            if b:
                return MusicIntent("song", _clean(b.group("q")),
                                   artist=_clean(b.group("a")))
            return MusicIntent("song", q)
        m = _THE_ALBUM_RE.match(body)
        if m:
            return MusicIntent("album", _clean(m.group("q")))
        m = _MOOD_FULL_RE.match(body)
        if m:
            mood = m.group("m").lower()
            return MusicIntent("mood", mood_query(mood), mood=mood,
                               shuffle=shuffle)
        b = _BY_RE.match(body)
        if b:
            return MusicIntent("song", _clean(b.group("q")),
                               artist=_clean(b.group("a")), shuffle=shuffle)
        s = _SOME_RE.match(body)
        if s:
            # "some skrillex": an artist (a mix of theirs), never a playlist.
            q = _clean(s.group("q"))
            return MusicIntent("artist", q, artist=q, shuffle=shuffle)
        if shuffle:
            # "shuffle skrillex" / "play skrillex on shuffle": you shuffle an
            # artist or a collection, not one song - a mix of theirs
            # (LIVE 113).
            q = _clean(body)
            return MusicIntent("artist", q, artist=q, shuffle=True)
        return MusicIntent("song", _clean(body), shuffle=shuffle)
    except Exception:
        return None


_PLAYLIST_WORD_RE = re.compile(r"\b(?:play\s*list|playlists?)\b", re.I)


def says_playlist(text) -> bool:
    """True when ``text`` (his words) names a playlist. Never raises."""
    try:
        return bool(_PLAYLIST_WORD_RE.search(str(text or "")))
    except Exception:
        return False


def same_name(a, b) -> bool:
    """True when two names are the same request ("Skrillex" / "skrillex",
    "the weeknd" / "weeknd"). Never raises."""
    try:
        def norm(x):
            t = _clean(x).lower()
            t = re.sub(r"^(?:the|some|my)\s+", "", t)
            return re.sub(r"[^a-z0-9]+", "", t)
        na, nb = norm(a), norm(b)
        return bool(na) and na == nb
    except Exception:
        return False


def play_query(intent: Optional[MusicIntent]) -> str:
    """The YouTube Music search for an intent: a mood -> its mix, an artist
    -> "<artist> mix", a song -> "<title> <artist>". '' for kinds that are
    not searched (playlists, library, transport, like). Never raises."""
    try:
        if intent is None:
            return ""
        if intent.kind == "mood":
            return intent.query
        if intent.kind == "artist":
            return f"{intent.query} mix"
        if intent.kind in ("song", "album"):
            return " ".join(p for p in (intent.query, intent.artist) if p)
        return ""
    except Exception:
        return ""
