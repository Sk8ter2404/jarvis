"""Which catalog song he meant (v3.0.38, brief L, sheet row J-551).

Live 2026-12-13: speech-to-text dropped a word and misspelled the artist of a
real song, and the iTunes resolver played the Search API's FIRST hit - a
different song by the same artist - without ever looking at its title. This
module scores EVERY candidate's title and artist against what was heard and
picks the best one only when it is a clear, good match:

  * normalised text (case, accents, punctuation, "feat." credits, bracketed
    and " - Remastered" style tags);
  * sound-alike words through a small phonetic key (a consonant skeleton:
    "poll" ~ "pole", "tolliver" ~ "toliver") blended with difflib;
  * the heard title may be only PART of the real one (dropped leading or
    trailing words, at a small penalty);
  * a "remix" / "live" / "acoustic" ... version is preferred only when one
    was asked for;
  * when the best title is weak, an ARTIST-CONSTRAINED second lookup (the
    artist's own songs, by the artistId the first lookup returned, else an
    artistTerm search) and the heard title scored against those.

``resolve(query, fetch)`` returns a Resolution: "match" (play it), "unsure"
(a title-and-artist ask with no clear good match: say so and name the closest
1-3, never a random hit), "weak" (no artist was named and nothing matched
well, a mood / genre ask "<mood> by <artist>", or an album of the named
artist - the caller's search page handles those as before), "none"
(no results) or "error" (the lookup itself failed). ``fetch(url)`` returns
the API's parsed JSON; tests fake it (no network here). Stdlib only, never
imports the monolith."""
from __future__ import annotations

import difflib
import re
import time
import unicodedata
import urllib.parse
from typing import Callable, NamedTuple, Optional

SEARCH_URL = ("https://itunes.apple.com/search?term={term}&entity=song"
              "&limit={limit}&media=music")
ARTIST_SONGS_URL = ("https://itunes.apple.com/lookup?id={artist_id}"
                    "&entity=song&limit=200")
ARTIST_TERM_URL = ("https://itunes.apple.com/search?term={term}&entity=song"
                   "&attribute=artistTerm&limit=200&media=music")
FIRST_LIMIT = 25
# No artist lookup STARTS once the resolve has run this long (each lookup has
# its own socket timeout; the resolve runs on the main thread's play path).
EXTRA_LOOKUP_BUDGET_S = 4.0

MATCH_MIN = 0.62      # the combined score a song needs to be played
TITLE_MIN = 0.60      # ...and its title alone (an artist never picks a song)
STRONG = 0.88         # a match this good needs no second lookup / tie check
TIE_MARGIN = 0.05     # a different title this close = not a clear winner
ARTIST_SAME = 0.80    # an API artist this close is the artist he named
DROP_PENALTY = 0.90   # the heard title is only part of the real one
CLOSEST_MAX = 3
CLOSEST_FLOOR = 0.35  # a runner-up below this is never named
CLOSEST_SPREAD = 0.25  # ...nor one this far below the best
TITLE_WEIGHT = 0.75   # title vs artist in the combined score
ALBUM_MIN = 0.80      # a heard "title" this close to an album of his artist

# Version tags that make a DIFFERENT recording; others (remastered, radio
# edit, single, deluxe ...) are the same song.
# v3.0.38 live retest (2026-12-14): "version" and "sessions" too - a
# "(Country Version)" / "(Piano Version)" / "(... Sessions)" row scored a
# full 1.0 for a bare title and tied the original.
VERSION_TAGS = frozenset({
    "remix", "live", "acoustic", "instrumental", "sped", "slowed", "karaoke",
    "cover", "demo", "reprise", "extended", "unplugged", "orchestral",
    "version", "sessions"})
# A cover / children's / tribute / karaoke recording (v3.0.38 live retest
# 2026-12-14: "play blinding lights" chose a cover over the original, which
# iTunes listed 8th). Matched as whole words on the candidate's normalised
# artist + album + title tags, or the genre; never held against a row when
# he asked for that kind (COVER_ASK_WORDS) or named its artist.
COVER_MARKS = (
    "kidz bop", "kids bop", "lullaby", "lullabies", "lullapop",
    "rockabye baby", "tribute", "karaoke", "made famous by",
    "in the style of", "originally performed", "renditions", "covers",
    "cover", "piano version", "instrumental version", "acoustic version",
    "string quartet", "vitamin string", "8 bit", "music box", "workout remix",
)
COVER_GENRES = frozenset({"childrens music", "children s music", "karaoke",
                          "fitness and workout"})
COVER_ASK_WORDS = frozenset({
    "karaoke", "cover", "covers", "tribute", "lullaby", "lullabies", "kidz",
    "kids", "piano", "instrumental", "rendition", "renditions", "bop",
    "version", "acoustic"})
# Title words that say nothing about WHICH song ("songs by <artist>").
_GENERIC_TITLE = frozenset({
    "song", "songs", "music", "something", "anything", "stuff", "track",
    "tracks", "some", "hits", "the", "a", "an", "any", "me", "more", "play",
    "his", "her", "their", "best", "top", "greatest", "new", "latest",
    "popular", "favorite", "favourite", "good", "old", "of", "album",
    "albums", "playlist", "record", "ep"})
# Mood / genre / style words: a " by <artist>" ask whose title is only these
# (and generic words) - "chill songs", "something upbeat", "acoustic covers" -
# is a mood ask for the search page, not a song title to be unsure about.
# (A real song titled with such words still matches through the whole-query
# reading.)
_MOOD_WORDS = frozenset({
    "chill", "chilled", "chilling", "relaxing", "relax", "calm", "mellow",
    "upbeat", "happy", "sad", "energetic", "hype", "party", "workout", "gym",
    "study", "studying", "sleep", "sleepy", "focus", "dance", "dancing",
    "rock", "pop", "rap", "hip", "hop", "hiphop", "jazz", "country", "rnb",
    "acoustic", "covers", "remixes", "instrumental", "instrumentals", "slow",
    "fast", "loud", "soft", "quiet", "romantic", "classic", "classics",
    "early", "older", "recent", "deep", "cuts", "vibes", "vibe", "jams",
    "bangers", "ballads", "emotional", "moody", "dark", "summer", "winter",
    "christmas", "holiday", "morning", "night", "evening", "driving", "mix",
    "radio", "station", "live", "love"})

_FEAT_BRACKET_RE = re.compile(
    r"\s*[\(\[]\s*(?:feat\.?|ft\.?|featuring|with)\s[^\)\]]*[\)\]]", re.I)
_FEAT_TAIL_RE = re.compile(r"\s+(?:feat\.?|ft\.?|featuring)\s+.*$", re.I)
_BRACKET_RE = re.compile(r"\s*[\(\[]([^\)\]]*)[\)\]]")
_DASH_TAG_RE = re.compile(r"\s+[-–—]\s+(.+)$")
_BY_RE = re.compile(r"\s+by\s+", re.I)
_ARTIST_SPLIT_RE = re.compile(
    r"\s*(?:,|&|\band\b|\bfeat\.?|\bft\.?|\bfeaturing\b|\bx\b|\bwith\b)\s*",
    re.I)


class Resolution(NamedTuple):
    status: str               # "match" | "unsure" | "weak" | "none" | "error"
    track: Optional[dict]     # {"name", "artist", "track_id", "url"} on match
    score: float              # the best candidate's score, 0..1
    closest: tuple            # ({"name", "artist", "score"}, ...) best first
    heard_title: str
    heard_artist: str


# ── text (pure) ──────────────────────────────────────────────────────────────
def norm(text) -> str:
    """Lower case, accents off, "&" -> "and", apostrophes dropped, every
    other non-alphanumeric a space. Pure."""
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace("&", " and ")
    s = re.sub(r"['’‘ʼ`]", "", s)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def split_title(title) -> tuple:
    """(bare normalised title, set of tag words) - "feat." credits dropped,
    bracketed parts and a " - <tag>" tail made tags. Pure."""
    s = _FEAT_BRACKET_RE.sub("", str(title or ""))
    s = _FEAT_TAIL_RE.sub("", s)
    tags = set()
    for m in _BRACKET_RE.finditer(s):
        tags.update(norm(m.group(1)).split())
    s = _BRACKET_RE.sub("", s)
    m = _DASH_TAG_RE.search(s)
    if m:
        tail = norm(m.group(1)).split()
        if set(tail) & (VERSION_TAGS | {"remastered", "remaster", "edit",
                                       "version", "mix", "single", "mono",
                                       "stereo", "bonus", "deluxe"}):
            tags.update(tail)
            s = s[:m.start()]
    return norm(s), tags


def _phon_word(w: str) -> str:
    if not w or w.isdigit():
        return w
    s = w
    for a, b in (("tch", "ch"), ("sch", "sk"), ("ph", "f"), ("gh", "g"),
                 ("ck", "k"), ("qu", "kw"), ("wh", "w"), ("kn", "n"),
                 ("wr", "r"), ("dg", "j"), ("x", "ks")):
        s = s.replace(a, b)
    s = re.sub(r"c(?=[eiy])", "s", s)
    s = s.replace("c", "k").replace("q", "k").replace("z", "s")
    head = "a" if s[0] in "aeiouy" else s[0]
    out = head + re.sub(r"[aeiouyhw]", "", s[1:])
    return re.sub(r"(.)\1+", r"\1", out)


def phonetic(text) -> str:
    """A sound-alike key: each word's consonant skeleton ("poll" and "pole"
    -> "pl", "tolliver" and "toliver" -> "tlvr"). Pure."""
    return " ".join(_phon_word(w) for w in norm(text).split())


def _ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _pair(a: str, b: str) -> float:
    """Likeness of two normalised strings: the spelling ratio, or a blend
    that lets a sound-alike count (never quite as much as the same words)."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    r = _ratio(a, b)
    p = _ratio(phonetic(a), phonetic(b))
    return max(r, 0.35 * r + 0.6 * p)


def text_sim(heard: str, real: str) -> float:
    """0..1: ``heard`` against ``real`` (both normalised), where ``heard``
    may be only a run of ``real``'s words (dropped words: DROP_PENALTY).
    Pure."""
    if not heard or not real:
        return 0.0
    best = _pair(heard, real)
    hw, rw = heard.split(), real.split()
    if len(hw) < len(rw):
        for n in {len(hw), len(hw) + 1}:
            if n >= len(rw):
                continue
            for i in range(len(rw) - n + 1):
                best = max(best, DROP_PENALTY
                           * _pair(heard, " ".join(rw[i:i + n])))
    return best


def _heard_variants(words: list, loose: bool) -> list:
    """[(heard text, factor), ...]: the heard words as said, then (at
    DROP_PENALTY) with filler words taken out ("the song Hello"; never down
    to mood words alone) and - when
    ``loose`` (an artist was named, so it is a song ask) - with 1-2 leading
    or trailing words taken off (a garbled extra word). Pure."""
    out = [(" ".join(words), 1.0)]
    kept = [w for w in words if w not in _GENERIC_TITLE]
    # ...but never down to mood words alone ("rock music": a mood ask).
    alts = [kept] if not all(w in _MOOD_WORDS for w in kept) else []
    if loose:
        for k in (1, 2):
            if len(words) - k >= 1:
                alts += [words[k:], words[:-k]]
    for alt in alts:
        t = " ".join(alt)
        if t and all(t != o[0] for o in out):
            out.append((t, DROP_PENALTY))
    return out


def title_score(heard, real, loose: bool = False) -> float:
    """0..1: how well the heard title names the real one. A version he asked
    for ("... remix") that the real title lacks costs 0.12; a version tag he
    did not ask for costs 0.04 (the original is preferred). A trailing tag
    word may also be part of the real title ("Long Live", "Take Cover"):
    both readings are scored and the better one kept. Filler / extra heard
    words: _heard_variants. Pure."""
    h_bare, h_tags = split_title(heard)
    r_bare, r_tags = split_title(real)
    r_ver = r_tags & VERSION_TAGS
    all_words = h_bare.split()
    words = list(all_words)
    asked = set()
    while len(words) > 1 and words[-1] in VERSION_TAGS:
        asked.add(words.pop())
    readings = [(words, asked | (h_tags & VERSION_TAGS))]
    if asked:
        readings.append((all_words, h_tags & VERSION_TAGS))
    best = 0.0
    for ws, want in readings:
        sim = max(f * text_sim(t, r_bare)
                  for t, f in _heard_variants(ws, loose))
        s = sim - 0.12 * len(want - r_ver) - 0.04 * len(r_ver - want)
        best = max(best, s)
    return max(0.0, min(1.0, best))


def artist_score(heard, real) -> float:
    """0..1: the heard artist against the catalog's (any one credited artist
    of a collaboration counts; a leading "the" is ignored). Pure."""
    h = re.sub(r"^the\s+", "", norm(heard))
    if not h:
        return 0.0
    parts = [str(real or "")] + _ARTIST_SPLIT_RE.split(str(real or ""))
    best = 0.0
    for p in parts:
        r = re.sub(r"^the\s+", "", norm(p))
        if r:
            best = max(best, _pair(h, r))
    return best


def heard_parts(query) -> list:
    """Every way to read the spoken query: [(title, artist), ...] - the whole
    query as a title (artist ""), then one split per " by " (a title can hold
    " by " itself: "Stand by Me"). A split whose title is only generic or
    mood words ("songs by <artist>", "chill songs by <artist>") is not a
    title. Pure."""
    q = " ".join(str(query or "").split())
    out = [(q, "")] if q else []
    for m in _BY_RE.finditer(q):
        t, a = q[:m.start()].strip(), q[m.end():].strip()
        if not t or not a:
            continue
        if _mood_only(t):
            continue
        out.append((t, a))
    return out


def score(title, artist, cand) -> tuple:
    """(combined, title score) of one candidate {"name", "artist"} for one
    reading of the query. Pure."""
    name, by = cand.get("name") or "", cand.get("artist") or ""
    if artist:
        t = title_score(title, name, loose=True)
        return TITLE_WEIGHT * t + (1 - TITLE_WEIGHT) * artist_score(
            artist, by), t
    # No artist named: the query may still hold one ("<artist> <title>",
    # "<title> <artist>") - its words are taken off and the rest is the
    # title. The artist alone never scores a song, nor does a mood phrase
    # left beside it ("rock music by <artist>": the search page's job).
    s = t = title_score(title, name)
    rest = _strip_artist(norm(title), by)
    if rest is not None and not _mood_only(rest[0]):
        t2, a2 = title_score(rest[0], name), rest[1]
        s2 = TITLE_WEIGHT * t2 + (1 - TITLE_WEIGHT) * a2
        if s2 > s:
            s, t = s2, t2
    return s, t


def _mood_only(title) -> bool:
    """True when every word of ``title`` is a generic or mood word ("chill
    songs", "rock music"): a mood ask, never a song title. Pure."""
    return all(w in _GENERIC_TITLE or w in _MOOD_WORDS
               for w in norm(title).split())


def _strip_artist(heard: str, artist) -> Optional[tuple]:
    """(the heard words left once ``artist`` is taken off its start or end,
    artist likeness) when a run there is close to the artist, else None.
    Pure."""
    hw = heard.split()
    best = None
    for a in {norm(artist), re.sub(r"^the\s+", "", norm(artist))}:
        aw = a.split()
        n = len(aw)
        if not n or n >= len(hw):
            continue
        for run, rest, tail in ((hw[:n], hw[n:], False),
                                (hw[-n:], hw[:-n], True)):
            if tail and rest and rest[-1] == "by":
                rest = rest[:-1]
            sim = _pair(" ".join(run), a)
            if rest and sim >= ARTIST_SAME and (best is None
                                               or sim > best[1]):
                best = (" ".join(rest), sim)
    return best


# ── candidates ───────────────────────────────────────────────────────────────
def candidates(data) -> list:
    """The songs in an iTunes Search / Lookup answer as
    [{"name", "artist", "track_id", "artist_id", "url"}], API order (an
    artist wrapper row and rows without a page are skipped). Pure."""
    out = []
    for r in (data or {}).get("results") or ():
        if not isinstance(r, dict):
            continue
        if r.get("wrapperType", "track") != "track":
            continue
        if r.get("kind", "song") != "song":
            continue
        url, name = r.get("trackViewUrl"), r.get("trackName")
        if not url or not name:
            continue
        out.append({"name": name, "artist": r.get("artistName") or "",
                    "album": r.get("collectionName") or "",
                    "track_id": r.get("trackId"),
                    "artist_id": r.get("artistId"),
                    "url": str(url).split("&uo=")[0],
                    # v3.0.38: for the original-over-cover tie break (rank)
                    "released": str(r.get("releaseDate") or "")[:10],
                    "genre": r.get("primaryGenreName") or ""})
    return out


def _is_cover(c) -> bool:
    """True when the candidate looks like a cover / karaoke / children's /
    tribute / instrumental recording (COVER_MARKS on its artist, album and
    title tags; COVER_GENRES). Pure."""
    _bare, tags = split_title(c.get("name"))
    text = " " + " ".join([norm(c.get("artist")), norm(c.get("album")),
                           " ".join(sorted(tags)),
                           norm(c.get("name"))]) + " "
    if any(f" {m} " in text for m in COVER_MARKS):
        return True
    return norm(c.get("genre")) in COVER_GENRES


def _asked_cover(query) -> bool:
    """His words ask for a cover-like version ("... karaoke", "... piano
    version", "kidz bop ..."). Pure."""
    return bool(set(norm(query).split()) & COVER_ASK_WORDS)


# A title's DOMINANT artist (rank's tie break): this many of its non-cover
# catalog rows (album, deluxe, hits, remix, live ...) and this many times the
# rows of any other artist for that title.
DOMINANT_MIN_ROWS = 4
DOMINANT_RATIO = 3


def _lead_artist(c) -> str:
    """The first credited artist, normalised ("A & B" / "A, B" -> "a"). Pure."""
    return norm(_ARTIST_SPLIT_RE.split(str(c.get("artist") or ""), 1)[0])


def _dominant_artists(cands) -> dict:
    """{bare title: lead artist} for the titles one artist clearly holds:
    at least DOMINANT_MIN_ROWS non-cover rows of that title (any version
    tag) and DOMINANT_RATIO times the rows of every other artist. A tie or a
    small lead names nobody (the API's order decides). Pure."""
    counts: dict = {}
    for c in cands:
        if _is_cover(c):
            continue
        per = counts.setdefault(split_title(c.get("name"))[0], {})
        lead = _lead_artist(c)
        per[lead] = per.get(lead, 0) + 1
    out = {}
    for bare, per in counts.items():
        ns = sorted(per.values(), reverse=True)
        runner = ns[1] if len(ns) > 1 else 0
        if ns[0] >= DOMINANT_MIN_ROWS and ns[0] >= DOMINANT_RATIO * runner:
            out[bare] = max(per, key=per.get)
    return out


def _key(c) -> tuple:
    return (split_title(c.get("name"))[0], norm(c.get("artist")))


def _merge(*lists) -> list:
    seen, out = set(), []
    for lst in lists:
        for c in lst:
            k = (c.get("track_id"),) if c.get("track_id") else _key(c)
            if k in seen:
                continue
            seen.add(k)
            out.append(c)
    return out


def rank(query, cands) -> list:
    """[(score, title score, reading, cand), ...] best first, one per
    distinct song (same bare title and artist: the API's earlier row).
    ``reading`` is the (title, artist) that scored. Pure.

    Equal scores (v3.0.38 live retest 2026-12-14: a bare "blinding lights"
    tied the original with a dozen covers, and iTunes listed a cover first
    and the original 8th) are broken by, in order: not a cover (_is_cover -
    unless he asked for one, _asked_cover), the title's DOMINANT artist
    (_dominant_artists - only when one artist clearly holds the catalog for
    that title), then the API's order (its popularity order: a row count or
    an earlier release date is never a cross-artist tie break - the fix-up
    review found "hello", "bad guy", "hurt" ... turning to an older or
    more-compiled song by a different artist)."""
    readings = heard_parts(query)
    covers_ok = _asked_cover(query)
    rows = []
    for i, c in enumerate(cands):
        best = None
        for t, a in readings:
            s, ts = score(t, a, c)
            if best is None or s > best[0]:
                best = (s, ts, (t, a))
        if best is not None:
            rows.append((best[0], best[1], best[2], i, c))
    dominant = _dominant_artists(cands)

    def _order(r):
        c = r[4]
        cover = 0 if covers_ok else int(_is_cover(c))
        bare = split_title(c.get("name"))[0]
        lead = 0 if dominant.get(bare) == _lead_artist(c) else 1
        return (-round(r[0], 9), cover, lead, r[3])
    rows.sort(key=_order)
    seen, out = set(), []
    for s, ts, reading, _i, c in rows:
        k = _key(c)
        if k in seen:
            continue
        seen.add(k)
        out.append((s, ts, reading, c))
    return out


def _named_artist(query) -> str:
    """The artist of the last " by " reading, or ''. Pure."""
    parts = [p for p in heard_parts(query) if p[1]]
    return parts[-1][1] if parts else ""


def _album_asked(ranked, query) -> bool:
    """True when the heard title of the " by <artist>" reading names an
    ALBUM of that artist among the candidates ("Scorpion by <artist>"): the
    search page plays albums, the song resolver must not call it unsure.
    Pure."""
    parts = [p for p in heard_parts(query) if p[1]]
    if not parts:
        return False
    title, artist = parts[-1]
    for _s, _t, _r, c in ranked:
        album = c.get("album") or ""
        if (album and artist_score(artist, c.get("artist")) >= ARTIST_SAME
                and title_score(title, album) >= ALBUM_MIN):
            return True
    return False


def _verdict(ranked, query) -> str:
    if not ranked:
        return "none"
    s, ts, reading, c = ranked[0]
    if s >= MATCH_MIN and ts >= TITLE_MIN:
        # A different title this close is never a clear winner - even at
        # STRONG (one heard word inside several of the artist's titles).
        bare = split_title(c.get("name"))[0]
        for s2, _ts2, _r2, c2 in ranked[1:]:
            if split_title(c2.get("name"))[0] != bare:
                return "unsure" if s2 >= s - TIE_MARGIN else "match"
        return "match"
    if not _named_artist(query) or _album_asked(ranked, query):
        return "weak"
    return "unsure"


def _artist_ids(cands, artist) -> list:
    ids = []
    for c in cands:
        aid = c.get("artist_id")
        if aid and aid not in ids and artist_score(artist, c.get("artist")) \
                >= ARTIST_SAME:
            ids.append(aid)
    return ids[:2]


def _say(c) -> str:
    return (f"{c.get('name')} by {c.get('artist')}" if c.get("artist")
            else str(c.get("name") or ""))


def _log(log, line) -> None:
    try:
        if log is not None:
            log(line)
    except Exception:
        pass


def resolve(query, fetch: Callable[[str], dict],
            log: Optional[Callable[[str], None]] = None,
            clock: Callable[[], float] = time.monotonic) -> Resolution:
    """The song he meant by ``query`` ("<title> by <artist>", a bare title,
    "<artist> <title>"). ``fetch(url)`` -> parsed JSON (may raise). One line
    '[music-resolve] heard <t> by <a> -> chose <t2> by <a2> (score s)' (or
    '-> unsure / weak ...') through ``log``. No artist lookup starts once
    EXTRA_LOOKUP_BUDGET_S has passed (``clock``). Never raises."""
    t0 = clock()
    q = " ".join(str(query or "").split())
    if not q:
        return Resolution("none", None, 0.0, (), "", "")
    try:
        first = candidates(fetch(SEARCH_URL.format(
            term=urllib.parse.quote(q), limit=FIRST_LIMIT)))
    except Exception as e:
        _log(log, f"[music-resolve] iTunes lookup failed for {q!r}: "
                  f"{type(e).__name__}: {e}")
        return Resolution("error", None, 0.0, (), q, "")
    cands = first
    ranked = rank(q, cands)
    artist = _named_artist(q)
    if artist and (not ranked or ranked[0][0] < STRONG
                   or _verdict(ranked, q) != "match"):
        # The best title is not a clear match: his artist's own songs.
        extra = []
        try:
            ids = _artist_ids(first, artist)
            urls = ([ARTIST_SONGS_URL.format(
                artist_id=urllib.parse.quote(str(aid))) for aid in ids]
                or [ARTIST_TERM_URL.format(term=urllib.parse.quote(artist))])
            for url in urls:
                if clock() - t0 >= EXTRA_LOOKUP_BUDGET_S:
                    _log(log, f"[music-resolve] artist lookup skipped for "
                              f"{artist!r}: over the "
                              f"{EXTRA_LOOKUP_BUDGET_S:.0f}s budget")
                    break
                extra += candidates(fetch(url))
        except Exception as e:
            _log(log, f"[music-resolve] artist lookup failed for "
                      f"{artist!r}: {type(e).__name__}")
        if extra:
            cands = _merge(first, extra)
            ranked = rank(q, cands)
    verdict = _verdict(ranked, q)
    if not ranked:
        _log(log, f"[music-resolve] heard {q} -> no song in the catalog")
        return Resolution("none", None, 0.0, (), q, artist)
    s, _ts, (h_t, h_a), best = ranked[0]
    heard = f"{h_t} by {h_a}" if h_a else h_t
    # The best, then only near-runners (never a list of unrelated songs).
    closest = tuple({"name": c.get("name") or "",
                     "artist": c.get("artist") or "", "score": round(sc, 2)}
                    for i, (sc, _t, _r, c) in enumerate(ranked[:CLOSEST_MAX])
                    if i == 0 or sc >= max(CLOSEST_FLOOR, s - CLOSEST_SPREAD))
    if verdict == "match":
        _log(log, f"[music-resolve] heard {heard} -> chose {_say(best)} "
                  f"(score {s:.2f})")
        track = {k: best.get(k) for k in ("name", "artist", "track_id",
                                          "url")}
        return Resolution("match", track, s, closest, h_t, h_a)
    _log(log, f"[music-resolve] heard {heard} -> {verdict}, closest "
              f"{_say(best)} (score {s:.2f})")
    if verdict == "unsure":
        # The heard reading for the honest line is the one naming the artist.
        parts = [p for p in heard_parts(q) if p[1]]
        if parts:
            h_t, h_a = parts[-1]
    return Resolution(verdict, None, s, closest, h_t, h_a)


UNSURE_PREFIX = "I'm not sure which song you meant"


def unsure_line(res: Resolution) -> str:
    """The honest line for an "unsure" resolution (the music honest-failure
    shape): what was heard, then the closest 1-3 songs. Pure."""
    heard = (f"'{res.heard_title}' by {res.heard_artist}" if res.heard_artist
             else f"'{res.heard_title}'")
    names = [f"'{c['name']}' by {c['artist']}" if c.get("artist")
             else f"'{c['name']}'" for c in res.closest if c.get("name")]
    if not names:
        return (f"{UNSURE_PREFIX}, sir - I heard {heard}, "
                f"and I couldn't find it.")
    said = names[0] if len(names) == 1 else (", ".join(names[:-1])
                                            + " or " + names[-1])
    return (f"{UNSURE_PREFIX}, sir - I heard {heard}. "
            f"The closest I found {'is' if len(names) == 1 else 'are'} "
            f"{said}.")
