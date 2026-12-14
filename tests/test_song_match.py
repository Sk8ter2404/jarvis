"""core.song_match (v3.0.38, brief L, sheet J-551): the iTunes resolver
scores every candidate against what was heard - never the API's first hit.

The brief's case: a heard "Poll by Don Tolliver" (a dropped leading word, a
misspelled artist) must play "No Pole", never the search API's first hit
"No Idea". Song titles and artists are public catalog data (other examples
are invented); the iTunes API is faked (no network)."""
from __future__ import annotations

import unittest
import urllib.parse

from core import song_match as sm

ARTIST = "Don Toliver"
ARTIST_ID = 1234
# The artist's catalog as the faked API knows it (API order).
TOLIVER = ["No Idea", "After Party", "Lose My Mind", "No Pole", "Bandit",
           "Tiramisu", "Private Landing (feat. Justin Bieber & Future)",
           "Way Bigger", "Cardigan", "Too Many Nights"]


def _row(name, artist=ARTIST, artist_id=ARTIST_ID, track_id=None, album=""):
    tid = track_id or abs(hash((name, artist))) % 10 ** 9
    return {"wrapperType": "track", "kind": "song", "trackName": name,
            "artistName": artist, "artistId": artist_id, "trackId": tid,
            "collectionName": album,
            "trackViewUrl": f"https://music.apple.com/us/song/x/{tid}?uo=4"
                            f"&uo=4"}


class FakeItunes:
    """Answers the three URL shapes core.song_match asks for and records
    every URL. ``search`` maps a search term (lower case) to rows; the
    artistId lookup returns ``by_id``; the artistTerm search ``by_term``."""

    def __init__(self, search=None, by_id=None, by_term=None, fail=False):
        self.search = {k.lower(): v for k, v in (search or {}).items()}
        self.by_id = by_id or {}
        self.by_term = {k.lower(): v for k, v in (by_term or {}).items()}
        self.fail = fail
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        if self.fail:
            raise OSError("offline")
        u = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(u.query)
        if u.path.endswith("/lookup"):
            aid = int(qs["id"][0])
            return {"results": [{"wrapperType": "artist",
                                 "artistName": ARTIST, "artistId": aid}]
                    + list(self.by_id.get(aid, []))}
        term = qs["term"][0].lower()
        if qs.get("attribute") == ["artistTerm"]:
            return {"results": list(self.by_term.get(term, []))}
        return {"results": list(self.search.get(term, []))}


def _resolve(query, api):
    logs = []
    res = sm.resolve(query, api, log=logs.append)
    return res, logs


class MisheardTitleTests(unittest.TestCase):
    """The brief's case: "Poll by Don Tolliver"."""

    def setUp(self):
        self.catalog = [_row(n) for n in TOLIVER]

    def test_first_hit_is_not_taken_when_its_title_does_not_match(self):
        # The general search answers with No Idea first and no "No Pole" at
        # all; the artist's own songs (by artistId) hold it.
        api = FakeItunes(
            search={"Poll by Don Tolliver": [_row("No Idea"),
                                             _row("Lose My Mind"),
                                             _row("After Party")]},
            by_id={ARTIST_ID: self.catalog})
        res, logs = _resolve("Poll by Don Tolliver", api)
        self.assertEqual(res.status, "match")
        self.assertEqual(res.track["name"], "No Pole")
        self.assertEqual(res.track["artist"], ARTIST)
        self.assertNotIn("&uo=", res.track["url"])
        # The second lookup was constrained to his artist.
        self.assertTrue(any("/lookup?id=1234" in u for u in api.urls))
        self.assertEqual(len(logs), 1)
        self.assertRegex(logs[0], r"^\[music-resolve\] heard Poll by Don "
                                  r"Tolliver -> chose No Pole by Don "
                                  r"Toliver \(score 0\.\d\d\)$")

    def test_candidate_lower_in_the_first_answer_wins_over_the_first(self):
        api = FakeItunes(search={"Poll by Don Tolliver": self.catalog},
                         by_id={ARTIST_ID: self.catalog})
        res, _ = _resolve("Poll by Don Tolliver", api)
        self.assertEqual(res.track["name"], "No Pole")

    def test_artist_term_lookup_when_no_artist_id_matches(self):
        api = FakeItunes(
            search={"Poll by Don Tolliver": [
                _row("Something Else", "Other Band", artist_id=9)]},
            by_term={"Don Tolliver": self.catalog})
        res, _ = _resolve("Poll by Don Tolliver", api)
        self.assertEqual(res.track["name"], "No Pole")
        self.assertTrue(any("attribute=artistTerm" in u for u in api.urls))


class ResolveCaseTests(unittest.TestCase):
    def test_exact_title_needs_no_second_lookup(self):
        api = FakeItunes(search={"Lose My Mind by Don Toliver": [
            _row("Lose My Mind"), _row("No Idea")]})
        res, logs = _resolve("Lose My Mind by Don Toliver", api)
        self.assertEqual(res.status, "match")
        self.assertEqual(res.track["name"], "Lose My Mind")
        self.assertEqual(len(api.urls), 1)
        self.assertIn("chose Lose My Mind by Don Toliver (score 1.00)",
                      logs[0])

    def test_misspelled_artist_still_matches(self):
        q = "Blinding Lights by the weekend"
        api = FakeItunes(search={q: [
            _row("Save Your Tears", "The Weeknd", 7),
            _row("Blinding Lights", "The Weeknd", 7)]})
        res, _ = _resolve(q, api)
        self.assertEqual(res.status, "match")
        self.assertEqual(res.track["name"], "Blinding Lights")

    def test_remix_suffix_prefers_the_original_unless_asked(self):
        rows = [_row("After Party (Remix)"), _row("After Party")]
        api = FakeItunes(search={"After Party by Don Toliver": rows,
                                 "After Party remix by Don Toliver": rows})
        res, _ = _resolve("After Party by Don Toliver", api)
        self.assertEqual(res.track["name"], "After Party")
        res, _ = _resolve("After Party remix by Don Toliver", api)
        self.assertEqual(res.track["name"], "After Party (Remix)")

    def test_feat_and_dash_tags_do_not_hurt_the_title(self):
        q = "Private Landing by Don Toliver"
        api = FakeItunes(search={q: [
            _row("Private Landing (feat. Justin Bieber & Future)"),
            _row("No Idea")]})
        res, _ = _resolve(q, api)
        self.assertEqual(res.track["name"],
                         "Private Landing (feat. Justin Bieber & Future)")
        self.assertGreaterEqual(sm.title_score(
            "Glass Harbor", "Glass Harbor - 2011 Remastered"), 0.95)

    def test_nothing_close_is_unsure_with_the_closest_named(self):
        q = "Purple Elephant by Don Toliver"
        api = FakeItunes(search={q: [_row("No Idea")]},
                         by_id={ARTIST_ID: [_row(n) for n in TOLIVER]})
        res, logs = _resolve(q, api)
        self.assertEqual(res.status, "unsure")
        self.assertIsNone(res.track)
        self.assertTrue(1 <= len(res.closest) <= 3)
        self.assertIn("-> unsure, closest", logs[0])
        line = sm.unsure_line(res)
        self.assertTrue(line.startswith(
            "I'm not sure which song you meant, sir - I heard "
            "'Purple Elephant' by Don Toliver. The closest I found "))
        self.assertIn(f"'{res.closest[0]['name']}' by Don Toliver", line)

    def test_near_tie_between_two_titles_is_unsure(self):
        q = "Moon by Example Band"
        api = FakeItunes(search={q: [
            _row("Noon", "Example Band", 5), _row("Moor", "Example Band", 5)]},
            by_id={5: []})
        res, _ = _resolve(q, api)
        self.assertEqual(res.status, "unsure")
        self.assertEqual(len(res.closest), 2)
        self.assertIn(" or ", sm.unsure_line(res))

    def test_no_artist_and_weak_is_left_to_the_search_page(self):
        q = "chill evening jazz"
        api = FakeItunes(search={q: [_row("Night Drive", "Example Trio", 3)]})
        res, _ = _resolve(q, api)
        self.assertEqual(res.status, "weak")
        self.assertIsNone(res.track)
        # An artist alone never scores one of the artist's songs.
        api = FakeItunes(search={"don toliver": [_row("No Idea")]})
        self.assertEqual(_resolve("don toliver", api)[0].status, "weak")
        # "songs by <artist>" names no title.
        api = FakeItunes(search={"songs by don toliver": [_row("No Idea")]})
        self.assertEqual(_resolve("songs by don toliver", api)[0].status,
                         "weak")

    def test_artist_inside_the_query_without_by(self):
        q = "queen bohemian rhapsody"
        api = FakeItunes(search={q: [
            _row("Another One Bites the Dust", "Queen", 8),
            _row("Bohemian Rhapsody", "Queen", 8)]})
        res, _ = _resolve(q, api)
        self.assertEqual(res.track["name"], "Bohemian Rhapsody")

    def test_title_holding_by(self):
        q = "Stand by Me"
        api = FakeItunes(search={q: [_row("Stand by Me", "Ben E. King", 4)]})
        res, _ = _resolve(q, api)
        self.assertEqual(res.status, "match")

    def test_failures(self):
        self.assertEqual(_resolve("", FakeItunes())[0].status, "none")
        res, logs = _resolve("No Pole by Don Toliver", FakeItunes(fail=True))
        self.assertEqual(res.status, "error")
        self.assertIn("lookup failed", logs[0])
        self.assertEqual(_resolve("No Pole by Don Toliver",
                                  FakeItunes())[0].status, "none")

    def test_second_lookup_failure_keeps_the_first_answer(self):
        calls = []

        def api(url):
            calls.append(url)
            if "/lookup" in url:
                raise OSError("offline")
            return {"results": [_row("No Pole"), _row("No Idea")]}
        res = sm.resolve("Poll by Don Tolliver", api)
        self.assertEqual(res.track["name"], "No Pole")
        self.assertEqual(len(calls), 2)


class ScoreTests(unittest.TestCase):
    def test_sound_alikes(self):
        self.assertEqual(sm.phonetic("poll"), sm.phonetic("pole"))
        self.assertEqual(sm.phonetic("Tolliver"), sm.phonetic("Toliver"))
        self.assertGreater(sm.title_score("Poll", "No Pole"),
                           sm.title_score("Poll", "No Idea") + 0.3)
        self.assertGreaterEqual(sm.artist_score("Don Tolliver", ARTIST), 0.9)

    def test_dropped_leading_word_is_a_partial_match(self):
        s = sm.title_score("Pole", "No Pole")
        self.assertGreaterEqual(s, 0.85)
        self.assertLess(s, 1.0)

    def test_collaboration_artist(self):
        self.assertGreaterEqual(
            sm.artist_score("Don Toliver", "Don Toliver & Example Guest"),
            0.99)

    def test_candidates_skip_wrappers_and_rows_without_a_page(self):
        out = sm.candidates({"results": [
            {"wrapperType": "artist", "artistName": ARTIST},
            {"wrapperType": "track", "kind": "song", "trackName": "X"},
            _row("No Pole")]})
        self.assertEqual([c["name"] for c in out], ["No Pole"])


class ReviewFixTests(unittest.TestCase):
    """v3.0.38 review fixes (invented artists; the API is faked)."""
    BAND = "Example Band"

    def _band(self, *names, aid=21, album=""):
        return [_row(n, self.BAND, aid, album=album) for n in names]

    def test_title_ending_in_a_version_word_is_an_exact_match(self):
        # "Long Live" / "Take Cover": the trailing word is the title, not a
        # version request - both readings are scored, the better kept.
        rows = self._band("Long Live", "Long Story Short", "Take Cover",
                          "Undercover")
        for q, want in (("Long Live by Example Band", "Long Live"),
                        ("Long Live", "Long Live"),
                        ("Take Cover by Example Band", "Take Cover")):
            with self.subTest(q=q):
                res, _ = _resolve(q, FakeItunes(search={q: rows}))
                self.assertEqual(res.status, "match")
                self.assertEqual(res.track["name"], want)
                self.assertEqual(res.score, 1.0)
        self.assertEqual(sm.title_score("Long Live", "Long Live"), 1.0)
        # A version asked for still prefers that version.
        self.assertGreater(sm.title_score("Hello remix", "Hello (Remix)"),
                           sm.title_score("Hello remix", "Hello"))

    def test_one_heard_word_in_several_titles_is_unsure_even_when_strong(self):
        rows = [_row(n, "Invented Artist", 22) for n in
                ("Midnight Rain", "Rain on Me", "Purple Rain Dance")]
        api = FakeItunes(search={"Rain by Invented Artist": rows},
                         by_id={22: rows})
        res, _ = _resolve("Rain by Invented Artist", api)
        self.assertEqual(res.status, "unsure")
        self.assertEqual(len(res.closest), 3)
        # The artist's own songs were looked at before saying so.
        self.assertTrue(any("/lookup?id=22" in u for u in api.urls))
        # The full title still plays.
        api = FakeItunes(search={"Midnight Rain by Invented Artist": rows})
        res, _ = _resolve("Midnight Rain by Invented Artist", api)
        self.assertEqual((res.status, res.track["name"]),
                         ("match", "Midnight Rain"))

    def test_filler_and_a_garbled_extra_word_are_forgiven(self):
        rows = self._band("Hello", "Hometown Lights", "Rolling Deep")
        for q in ("the song Hello by Example Band",
                  "the track Hello by Example Band",
                  "Hello song by Example Band"):
            with self.subTest(q=q):
                res, _ = _resolve(q, FakeItunes(search={q: rows}))
                self.assertEqual(res.status, "match")
                self.assertEqual(res.track["name"], "Hello")
        # The brief's own example: a garbled leading word.
        q = "Playmoke Pole by Don Tolliver"
        api = FakeItunes(search={q: [_row("No Idea")]},
                         by_id={ARTIST_ID: [_row(n) for n in TOLIVER]})
        res, _ = _resolve(q, api)
        self.assertEqual(res.status, "match")
        self.assertEqual(res.track["name"], "No Pole")

    def test_mood_asks_by_an_artist_go_to_the_search_page(self):
        rows = self._band("We Will Rock Them", "Night Parade", "Glass Kite")
        for q in ("chill songs by Example Band",
                  "something upbeat by Example Band",
                  "acoustic covers by Example Band",
                  "rock music by Example Band"):
            with self.subTest(q=q):
                api = FakeItunes(search={q: rows}, by_id={21: rows})
                res, _ = _resolve(q, api)
                self.assertEqual(res.status, "weak")
                self.assertIsNone(res.track)
                # A mood ask needs no artist lookup.
                self.assertEqual(len(api.urls), 1)

    def test_an_album_of_the_artist_goes_to_the_search_page(self):
        rows = (self._band("Paper Moons", "Low Tide", album="Glass Garden")
                + self._band("Night Parade", album="Other Days"))
        for q in ("Glass Garden by Example Band",
                  "the album Glass Garden by Example Band"):
            with self.subTest(q=q):
                res, _ = _resolve(q, FakeItunes(search={q: rows},
                                                by_id={21: rows}))
                self.assertEqual(res.status, "weak")
        # A title naming no song and no album is still said honestly.
        q = "Purple Elephant by Example Band"
        res, _ = _resolve(q, FakeItunes(search={q: rows}, by_id={21: rows}))
        self.assertEqual(res.status, "unsure")

    def test_artist_lookups_stop_at_the_time_budget(self):
        class Clock:
            t = 0.0

            def __call__(self):
                return self.t
        clock = Clock()
        first = [_row("No Idea"), _row("Bandit", artist_id=ARTIST_ID + 1)]
        calls = []

        def api(url, step):
            calls.append(url)
            clock.t += step
            if "/lookup" in url:
                return {"results": [_row(n) for n in TOLIVER]}
            return {"results": first}
        # A slow first lookup: no artist lookup starts at all.
        logs = []
        res = sm.resolve("Poll by Don Tolliver", lambda u: api(u, 5.0),
                         log=logs.append, clock=clock)
        self.assertEqual(len(calls), 1)
        self.assertNotEqual(res.status, "match")
        self.assertTrue(any("over the 4s budget" in ln for ln in logs))
        # Two artist ids, each lookup slow: the second never starts.
        calls.clear()
        clock.t = 0.0
        res = sm.resolve("Poll by Don Tolliver", lambda u: api(u, 2.5),
                         clock=clock)
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.track["name"], "No Pole")


def _dated(name, artist, album, released, genre="Pop", artist_id=None):
    r = _row(name, artist=artist, artist_id=artist_id or abs(hash(artist)) % 999,
             album=album)
    r["releaseDate"] = f"{released}T08:00:00Z"
    r["primaryGenreName"] = genre
    return r


# v3.0.38 live retest (2026-12-14): a bare "<title>" chose a COVER (score
# 1.00) - the live iTunes answer listed a remix first, then covers, a
# children's version and a lullaby, and the original artist's album row
# only 9th. Invented names, the live answer's SHAPE.
_ORIGINAL = "The Example Tides"
_COVER_ANSWER = [
    _dated("Glass Harbor (Remix)", f"{_ORIGINAL} & Guest", "Glass Harbor (Remix) - Single", "2020-12-04"),
    _dated("Glass Harbor", "Covering Singer", "Glass Harbor - Single", "2020-05-15"),
    _dated("Glass Harbor (Country Version)", "Twang Artist", "Glass Harbor (Country Version) - Single", "2024-03-09", "Country"),
    _dated("Glass Harbor", "KIDZ BOP Kids", "KIDZ BOP 2021", "2020-04-17", "Children's Music"),
    _dated("Glass Harbor", "Pop Punk Band", "Glass Harbor - Single", "2021-07-30", "Alternative"),
    _dated("Glass Harbor", "Rock Act", "Introvert", "2021-11-18", "Rock"),
    _dated("Glass Harbor", _ORIGINAL, "After Midnight", "2019-11-29", "R&B/Soul"),
    _dated("Glass Harbor", _ORIGINAL, "After Midnight (Deluxe)", "2019-11-29", "R&B/Soul"),
    _dated("Glass Harbor", "Lullapop", "Lullapop 4", "2021-05-07", "Children's Music"),
    _dated("Glass Harbor (Piano Version)", "Keys & Piano Tribute Players", "Glass Harbor (Piano Version) - Single", "2020-04-17", "Easy Listening"),
    _dated("Glass Harbor", _ORIGINAL, "The Highlights", "2019-11-29", "R&B/Soul"),
    _dated("Glass Harbor", "Karaoke Stars", "Glass Harbor (Made Famous by The Example Tides)", "2020-02-01"),
]


class OriginalOverCoverTests(unittest.TestCase):
    def api(self, *terms):
        return FakeItunes(search={t: _COVER_ANSWER for t in terms})

    def test_a_bare_title_plays_the_original_not_the_first_cover(self):
        res, logs = _resolve("glass harbor", self.api("glass harbor"))
        self.assertEqual(res.status, "match")
        self.assertEqual((res.track["name"], res.track["artist"]),
                         ("Glass Harbor", _ORIGINAL))
        self.assertIn("After Midnight", [r["collectionName"] for r in
                                         _COVER_ANSWER if r["trackId"] ==
                                         res.track["track_id"]])
        self.assertIn(f"chose Glass Harbor by {_ORIGINAL}", logs[-1])

    def test_a_cover_artist_he_names_is_still_played(self):
        res, _ = _resolve("glass harbor by covering singer",
                          self.api("glass harbor by covering singer"))
        self.assertEqual(res.track["artist"], "Covering Singer")

    def test_asking_for_a_karaoke_or_cover_is_not_penalised(self):
        for q in ("glass harbor karaoke", "glass harbor piano version"):
            with self.subTest(q=q):
                rows = _COVER_ANSWER + [_dated("Glass Harbor (Karaoke)",
                                               "Karaoke Stars", "Hits",
                                               "2020-02-01")]
                res, _ = _resolve(q, FakeItunes(search={q: rows}))
                self.assertNotEqual(res.track["artist"], _ORIGINAL, q)

    def test_version_and_sessions_are_version_tags(self):
        self.assertIn("version", sm.VERSION_TAGS)
        self.assertIn("sessions", sm.VERSION_TAGS)
        self.assertLess(sm.title_score("glass harbor",
                                       "Glass Harbor (Country Version)"), 1.0)

    def test_candidates_keep_the_release_date_and_genre(self):
        c = sm.candidates({"results": [_COVER_ANSWER[3]]})[0]
        self.assertEqual(c["released"], "2020-04-17")
        self.assertEqual(c["genre"], "Children's Music")
        self.assertTrue(sm._is_cover(c))
        self.assertFalse(sm._is_cover(sm.candidates(
            {"results": [_COVER_ANSWER[6]]})[0]))

    def test_equal_scores_without_dates_keep_the_api_order(self):
        rows = [_row("Same Song", artist="First Band", artist_id=1),
                _row("Same Song", artist="Second Band", artist_id=2)]
        ranked = sm.rank("same song", sm.candidates({"results": rows}))
        self.assertEqual(ranked[0][3]["artist"], "First Band")

    # Fix-up review (2026-12-14): a row count or an earlier release date of
    # a DIFFERENT artist never outranks the API's popularity order - only a
    # title one artist clearly holds does. Invented names, real shapes.
    def test_an_older_song_by_another_artist_never_outranks_the_api_first(self):
        rows = [_dated("Night Shift", "New Star", "Night Shift - Album",
                       "2019-03-29"),
                _dated("Night Shift", "Old Rapper", "Old Rapper LP",
                       "2013-11-05", "Hip-Hop/Rap")]
        res, _ = _resolve("night shift",
                          FakeItunes(search={"night shift": rows}))
        self.assertEqual(res.track["artist"], "New Star")

    def test_a_few_more_compilation_rows_never_outrank_the_api_first(self):
        rows = [_dated("Greetings", "Big Ballad Singer", "Quarter Century",
                       "2015-10-23"),
                _dated("Greetings", "Soul Veteran", "Slow Lane Days",
                       "1983-10-11", "R&B/Soul"),
                _dated("Greetings", "Soul Veteran", "The Definitive Hits",
                       "1983-10-11", "R&B/Soul")]
        res, _ = _resolve("greetings", FakeItunes(search={"greetings": rows}))
        self.assertEqual(res.track["artist"], "Big Ballad Singer")

    def test_dominant_artist_needs_a_clear_lead(self):
        cands = sm.candidates({"results": _COVER_ANSWER})
        self.assertEqual(sm._dominant_artists(cands),
                         {"glass harbor": sm.norm(_ORIGINAL)})
        two_each = sm.candidates({"results": [
            _dated("Same Song", "Band A", "A1", "2001-01-01"),
            _dated("Same Song", "Band A", "A2", "2001-01-01"),
            _dated("Same Song", "Band B", "B1", "1990-01-01"),
            _dated("Same Song", "Band B", "B2", "1990-01-01")]})
        self.assertEqual(sm._dominant_artists(two_each), {})


if __name__ == "__main__":
    unittest.main()
