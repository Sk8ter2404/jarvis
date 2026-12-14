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
well - the caller's search page handles moods / genres as before), "none"
(no results) or "error" (the lookup itself failed). ``fetch(url)`` returns
the API's parsed JSON; tests fake it (no network here). Stdlib only, never
imports the monolith."""
from __future__ import annotations

import difflib
import re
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

# Version tags that make a DIFFERENT recording; others (remastered, radio
# edit, single, deluxe ...) are the same song.
VERSION_TAGS = frozenset({
    "remix", "live", "acoustic", "instrumental", "sped", "slowed", "karaoke",
    "cover", "demo", "reprise", "extended", "unplugged", "orchestral"})
# Title words that say nothing about WHICH song ("songs by <artist>").
_GENERIC_TITLE = frozenset({
    "song", "songs", "music", "something", "anything", "stuff", "track",
    "tracks", "some", "hits", "the", "a", "an", "any", "me", "more", "play",
    "his", "her", "their", "best", "top", "greatest", "new", "latest",
    "popular", "favorite", "favourite", "good", "old", "of"})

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


def title_score(heard, real) -> float:
    """0..1: how well the heard title names the real one. A version he asked
    for ("... remix") that the real title lacks costs 0.12; a version tag he
    did not ask for costs 0.04 (the original is preferred). Pure."""
    h_bare, h_tags = split_title(heard)
    words = h_bare.split()
    asked = set()
    while len(words) > 1 and words[-1] in VERSION_TAGS:
        asked.add(words.pop())
    asked |= (h_tags & VERSION_TAGS)
    r_bare, r_tags = split_title(real)
    r_ver = r_tags & VERSION_TAGS
    s = text_sim(" ".join(words), r_bare)
    s -= 0.12 * len(asked - r_ver) + 0.04 * len(r_ver - asked)
    return max(0.0, min(1.0, s))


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
    " by " itself: "Stand by Me"). A split whose title is only generic words
    ("songs by <artist>") is not a title. Pure."""
    q = " ".join(str(query or "").split())
    out = [(q, "")] if q else []
    for m in _BY_RE.finditer(q):
        t, a = q[:m.start()].strip(), q[m.end():].strip()
        if not t or not a:
            continue
        if all(w in _GENERIC_TITLE for w in norm(t).split()):
            continue
        out.append((t, a))
    return out


def score(title, artist, cand) -> tuple:
    """(combined, title score) of one candidate {"name", "artist"} for one
    reading of the query. Pure."""
    name, by = cand.get("name") or "", cand.get("artist") or ""
    if artist:
        t = title_score(title, name)
        return TITLE_WEIGHT * t + (1 - TITLE_WEIGHT) * artist_score(
            artist, by), t
    # No artist named: the query may still hold one ("<artist> <title>",
    # "<title> <artist>") - its words are taken off and the rest is the
    # title. The artist alone never scores a song.
    s = t = title_score(title, name)
    rest = _strip_artist(norm(title), by)
    if rest is not None:
        t2, a2 = title_score(rest[0], name), rest[1]
        s2 = TITLE_WEIGHT * t2 + (1 - TITLE_WEIGHT) * a2
        if s2 > s:
            s, t = s2, t2
    return s, t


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
                    "track_id": r.get("trackId"),
                    "artist_id": r.get("artistId"),
                    "url": str(url).split("&uo=")[0]})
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
    distinct song (same bare title and artist: the API's earlier row), ties
    to the API's order. ``reading`` is the (title, artist) that scored. Pure."""
    readings = heard_parts(query)
    rows = []
    for i, c in enumerate(cands):
        best = None
        for t, a in readings:
            s, ts = score(t, a, c)
            if best is None or s > best[0]:
                best = (s, ts, (t, a))
        if best is not None:
            rows.append((best[0], best[1], best[2], i, c))
    rows.sort(key=lambda r: (-r[0], r[3]))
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


def _verdict(ranked, query) -> str:
    if not ranked:
        return "none"
    s, ts, reading, c = ranked[0]
    if s >= MATCH_MIN and ts >= TITLE_MIN:
        if s >= STRONG:
            return "match"
        bare = split_title(c.get("name"))[0]
        for s2, _ts2, _r2, c2 in ranked[1:]:
            if split_title(c2.get("name"))[0] != bare:
                return "unsure" if s2 >= s - TIE_MARGIN else "match"
        return "match"
    return "unsure" if _named_artist(query) else "weak"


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
            log: Optional[Callable[[str], None]] = None) -> Resolution:
    """The song he meant by ``query`` ("<title> by <artist>", a bare title,
    "<artist> <title>"). ``fetch(url)`` -> parsed JSON (may raise). One line
    '[music-resolve] heard <t> by <a> -> chose <t2> by <a2> (score s)' (or
    '-> unsure / weak ...') through ``log``. Never raises."""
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
    if artist and (not ranked or ranked[0][0] < STRONG):
        # The best title is not a clear match: his artist's own songs.
        extra = []
        try:
            ids = _artist_ids(first, artist)
            for aid in ids:
                extra += candidates(fetch(ARTIST_SONGS_URL.format(
                    artist_id=urllib.parse.quote(str(aid)))))
            if not ids:
                extra = candidates(fetch(ARTIST_TERM_URL.format(
                    term=urllib.parse.quote(artist))))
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


def unsure_line(res: Resolution) -> str:
    """The honest line for an "unsure" resolution (the music honest-failure
    shape): what was heard, then the closest 1-3 songs. Pure."""
    heard = (f"'{res.heard_title}' by {res.heard_artist}" if res.heard_artist
             else f"'{res.heard_title}'")
    names = [f"'{c['name']}' by {c['artist']}" if c.get("artist")
             else f"'{c['name']}'" for c in res.closest if c.get("name")]
    if not names:
        return (f"I'm not sure which song you meant, sir - I heard {heard}, "
                f"and I couldn't find it.")
    said = names[0] if len(names) == 1 else (", ".join(names[:-1])
                                            + " or " + names[-1])
    return (f"I'm not sure which song you meant, sir - I heard {heard}. "
            f"The closest I found {'is' if len(names) == 1 else 'are'} "
            f"{said}.")
