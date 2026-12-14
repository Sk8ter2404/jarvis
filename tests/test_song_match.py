"""core.song_match (v3.0.38, brief L, sheet J-551): the iTunes resolver
scores every candidate against what was heard - never the API's first hit.

Live 2026-12-13 the spoken "No Pole" by Don Toliver reached the resolver as
"Poll by Don Tolliver" (a dropped leading word, a misspelled artist) and the
first search hit, "No Idea", played. Song titles and artists are public
catalog data; the iTunes API is faked (no network)."""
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


def _row(name, artist=ARTIST, artist_id=ARTIST_ID, track_id=None):
    tid = track_id or abs(hash((name, artist))) % 10 ** 9
    return {"wrapperType": "track", "kind": "song", "trackName": name,
            "artistName": artist, "artistId": artist_id, "trackId": tid,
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


class LiveCaseTests(unittest.TestCase):
    """The exact 12-13 case: "Poll by Don Tolliver"."""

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


if __name__ == "__main__":
    unittest.main()
