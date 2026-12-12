"""Conversation-memory fix cluster (v3.0.36, the 2026-12-11 live daily test).

Each class reproduces one live miss, with no monolith and no real machine
(the volume endpoint, the screen timeline, the web and the LLM are fakes):

  * "ok that's too loud put it back to where it was" after two volume nudges
    undid one nudge only - the level before JARVIS's first change is now
    remembered and restore_volume puts it back;
  * "what were we just talking about" mid-session got "Welcome back, sir ...
    no clear recollection";
  * "what do you know about me" ran the dossier on his first name and sent
    it to a web lookup;
  * "what do I do for work" / "what did I tell you about my truck" missed the
    stored facts;
  * "most recent thing you learned", "is your memory full" and "what did you
    see on my screen a minute ago";
  * "and what's float" after a project-management answer loaded WINDOW
    MANAGEMENT;
  * follow-up math, subnet host counts and primality were guessed;
  * the repeat-question tell fired on timer checks.

    python tools/run_tests.py tests.test_conversation_memory_v3036
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import unittest
from unittest import mock

from core import action_fit as af
from core import actions
from core import fast_paths as fp
from core import prompt_router as pr
from core import prompts
from core import spoken_math as sm
from core import stop_undo as su


# ── 1. "put it back" restores the earlier volume ─────────────────────────

class _FakeEndpoint:
    def __init__(self, level):
        self.level = level / 100.0
        self.muted = 0

    def GetMasterVolumeLevelScalar(self):
        return self.level

    def SetMasterVolumeLevelScalar(self, v, _ctx):
        self.level = v

    def GetMute(self):
        return self.muted

    def SetMute(self, m, _ctx):
        self.muted = m


def _e(action, at, turn, result="ok", **kw):
    d = {"action": action, "arg": "", "result": result, "at": at,
         "turn": turn}
    d.update(kw)
    return d


class UndoLineTests(unittest.TestCase):
    def test_complaint_clause_is_peeled(self):
        for said in ("ok thats too loud put it back to where it was",
                     "ok that's too loud put it back to where it was",
                     "That's way too loud, put it back.",
                     "too quiet, put it back", "it's too loud, change it "
                     "back", "that's not right, undo that",
                     "put it back to where it was before"):
            with self.subTest(said=said):
                self.assertTrue(su.is_undo_request(said))

    def test_a_complaint_alone_is_not_an_undo(self):
        for said in ("that's too loud", "it's too quiet", "too loud",
                     "that's too loud, turn it down"):
            with self.subTest(said=said):
                self.assertFalse(su.is_undo_request(said))

    def test_live_two_nudges_then_put_it_back_plans_a_restore(self):
        now = 10_000.0
        hist = [_e("volume_up", now - 40, 5, "volume up to 14 percent, sir"),
                _e("volume_up", now - 20, 6, "volume up to 16 percent, sir")]
        self.assertEqual(
            su.plan_undo("ok thats too loud put it back to where it was",
                         hist, now),
            ("volume", [("volume_down", "")]))

    def test_set_volume_plans_a_restore(self):
        now = 10_000.0
        hist = [_e("set_volume", now - 10, 3, "volume set to 60 percent, sir")]
        self.assertEqual(su.plan_undo("put it back", hist, now),
                         ("volume", []))

    def test_the_file_undo_still_needs_its_own_route(self):
        now = 10_000.0
        self.assertEqual(su.plan_undo(
            "put it back", [_e("move_file", now - 10, 3, "moved")], now),
            ("files",))
        self.assertEqual(su.plan_undo(
            "that's wrong, put the file back",
            [_e("volume_up", now - 10, 3, "volume up")], now), ("files",))


class RestoreVolumeTests(unittest.TestCase):
    def setUp(self):
        actions._forget_volume_before()
        self.ep = _FakeEndpoint(12)
        # _act_set_volume calls core.actions._bc() first (for the spoken-
        # number parser), and the real one imports bobert_companion, which
        # needs sounddevice - absent on the Linux CI runner. A fake monolith
        # keeps the class hermetic, as tests/test_actions_sec1.py does; its
        # parser is only reached for a non-digit level.
        self.fake_bc = mock.Mock()
        self.fake_bc._parse_spoken_number.return_value = None
        for target, kw in (("_endpoint_volume", {"return_value": self.ep}),
                           ("_volume_nudge_pct", {"return_value": 2}),
                           ("_bc", {"return_value": self.fake_bc})):
            p = mock.patch.object(actions, target, **kw)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(actions._forget_volume_before)

    def _level(self):
        return int(round(self.ep.level * 100))

    def test_live_two_nudges_then_restore(self):
        self.assertIn("14", actions._act_volume_up())
        self.assertIn("16", actions._act_volume_up())
        self.assertEqual(actions.remembered_volume_before(), 12)
        res = actions._act_restore_volume()
        self.assertEqual(res, "volume back to 12 percent, sir")
        self.assertEqual(self._level(), 12)
        # Restored once: nothing left to restore.
        self.assertEqual(actions._act_restore_volume(),
                         actions.NO_EARLIER_VOLUME)

    def test_set_volume_remembers_the_level_before(self):
        self.assertEqual(actions._act_set_volume("40"),
                         "volume set to 40 percent, sir")
        self.assertEqual(self._level(), 40)
        self.assertEqual(actions.remembered_volume_before(), 12)
        self.assertEqual(actions._act_restore_volume(),
                         "volume back to 12 percent, sir")
        self.assertEqual(self._level(), 12)
        # A digit level never needs the monolith's spoken-number parser.
        self.fake_bc._parse_spoken_number.assert_not_called()

    def test_a_run_expires_after_the_undo_window(self):
        actions._note_volume_before(30, now=1000.0)
        self.assertEqual(actions.remembered_volume_before(now=1100.0), 30)
        self.assertIsNone(actions.remembered_volume_before(
            now=1000.0 + su.UNDO_WINDOW_S + 1))
        # A change after the window starts a new run.
        actions._note_volume_before(50, now=1000.0 + su.UNDO_WINDOW_S + 5)
        self.assertEqual(actions.remembered_volume_before(
            now=1000.0 + su.UNDO_WINDOW_S + 6), 50)

    def test_nothing_on_record_is_an_honest_failure(self):
        res = actions._act_restore_volume()
        self.assertEqual(res, actions.NO_EARLIER_VOLUME)
        self.assertIn("couldn't", res)
        self.assertEqual(self._level(), 12)

    def test_a_failed_read_back_is_not_success(self):
        actions._note_volume_before(20)

        class Stuck(_FakeEndpoint):
            def SetMasterVolumeLevelScalar(self, v, _ctx):
                pass
        with mock.patch.object(actions, "_endpoint_volume",
                               return_value=Stuck(70)):
            res = actions._act_restore_volume()
        self.assertIn("couldn't put the volume back", res)


# ── 2. "what were we just talking about" mid-session ─────────────────────

class _FakeBc:
    def __init__(self, history, said):
        self.conversation_history = history
        self._turn_in_progress = [True]
        self._last_user_text = [said]
        self.systems = []
        self.resume_calls = 0

    def _llm_quick(self, system, user, max_tokens, caller):
        self.systems.append((system, user))
        return "We were just going over your projects, sir."

    def _build_session_resume(self, force=False):
        self.resume_calls += 1
        return ("Welcome back, sir. I'm afraid I have no clear recollection "
                "of where we left off — shall we pick something fresh?", {})


class MidSessionRecallTests(unittest.TestCase):
    ASK = "what were we just talking about"

    def _bc(self, history, said=None):
        bc = _FakeBc(history, self.ASK if said is None else said)
        p = mock.patch.object(actions, "_bc", return_value=bc)
        p.start()
        self.addCleanup(p.stop)
        return bc

    def test_live_mid_session_never_says_welcome_back(self):
        bc = self._bc([
            {"role": "user", "content": "what projects am I working on"},
            {"role": "assistant", "content": "The rover and the resume."},
            {"role": "user", "content": self.ASK},
        ])
        out = actions._act_session_resume("")
        self.assertNotIn("Welcome back", out)
        self.assertEqual(bc.resume_calls, 0)
        system, transcript = bc.systems[-1]
        self.assertIn("just talking about", system)
        self.assertIn("what projects am I working on", transcript)
        self.assertNotIn(self.ASK, transcript)

    def test_a_fresh_session_still_resumes_the_last_one(self):
        bc = self._bc([{"role": "user", "content": "where did we leave off"}],
                      said="where did we leave off")
        out = actions._act_session_resume("")
        self.assertEqual(bc.resume_calls, 1)
        self.assertIn("Welcome back", out)

    def test_naming_an_earlier_session_keeps_the_resume(self):
        said = "where did we leave off last time"
        bc = self._bc([
            {"role": "user", "content": "turn the lights on please"},
            {"role": "user", "content": said},
        ], said=said)
        actions._act_session_resume("")
        self.assertEqual(bc.resume_calls, 1)

    def test_a_conversation_restored_after_a_restart_counts_as_ongoing(self):
        # Pinned (verifier 2026-12-11): core/conversation_resume puts a
        # recent conversation back after a quick restart, so "where did we
        # leave off" recaps it (no "Welcome back"); "before the restart"
        # still asks for the prior-session resume.
        restored = [
            {"role": "user", "content": "what projects am I working on"},
            {"role": "assistant", "content": "The rover and the resume."},
        ]
        bc = self._bc(restored + [{"role": "user",
                                   "content": "where did we leave off"}],
                      said="where did we leave off")
        out = actions._act_session_resume("")
        self.assertEqual(bc.resume_calls, 0)
        self.assertNotIn("Welcome back", out)
        said = "where did we leave off before the restart"
        bc = self._bc(restored + [{"role": "user", "content": said}],
                      said=said)
        actions._act_session_resume("")
        self.assertEqual(bc.resume_calls, 1)

    def test_the_recall_action_reads_it_as_this_conversation(self):
        for said in (self.ASK, "what was I just saying",
                     "what did we just talk about"):
            with self.subTest(said=said):
                self.assertTrue(actions._conversation_summary_requested(said))
        self.assertFalse(actions._conversation_summary_requested(
            "what were we talking about yesterday"))


# ── 3. the owner's file stays local ───────────────────────────────────────

class OwnerDossierTests(unittest.TestCase):
    def setUp(self):
        import skills.dossier as d
        self.d = d
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.mem = os.path.join(self.tmp, "mem.json")
        with open(self.mem, "w", encoding="utf-8") as f:
            json.dump({"facts": ["Owner likes tea.",
                                 "Owner works as an IT technician."],
                       "projects": ["the rover"]}, f)
        for p in (mock.patch.object(d, "_MEMORY_FILE", self.mem),
                  mock.patch("core.config.USER_NAME", "Sam Example")):
            p.start()
            self.addCleanup(p.stop)

    def test_owner_subjects(self):
        for t in ("me", "Me", "myself", "the owner", "Sam", "sam example",
                  "Sam's", "SAM"):
            with self.subTest(t=t):
                self.assertTrue(self.d.is_owner_subject(t))
        for t in ("Samsung", "the printer", "", "Tesla"):
            with self.subTest(t=t):
                self.assertFalse(self.d.is_owner_subject(t))

    def test_live_dossier_on_his_name_never_reaches_the_web(self):
        web = mock.Mock(side_effect=AssertionError("web lookup"))
        with mock.patch.object(self.d, "_gather_web", web), \
                mock.patch.object(self.d, "_gather_logs", return_value=[]), \
                mock.patch.object(self.d, "_gather_tasks", return_value=[]):
            for subject in ("Sam", "me"):
                data = self.d.compile_dossier(subject)
                self.assertEqual(data["web"], "")
                self.assertEqual(data["topic"], "you")
                self.assertEqual(data["facts"][0],
                                 "Owner works as an IT technician.")
                self.assertEqual(len(data["facts"]), 3)
        web.assert_not_called()

    def test_another_subject_still_looks_up_the_web(self):
        with mock.patch.object(self.d, "_gather_web",
                               return_value="A printer.") as web, \
                mock.patch.object(self.d, "_gather_logs", return_value=[]), \
                mock.patch.object(self.d, "_gather_tasks", return_value=[]):
            self.d.compile_dossier("the printer")
        web.assert_called_once()


class OwnerMemoryRuleTests(unittest.TestCase):
    def test_live_dossier_on_owner_question_is_refused(self):
        for said, name in (("what do you know about me", "dossier"),
                           ("hey jarvis what do you know about me",
                            "whats_on_file"),
                           ("what do I do for work", "web_search"),
                           ("do you remember what i told you about my truck",
                            "session_memory_recall"),
                           ("what do you know about me", "session_resume")):
            with self.subTest(said=said, name=name):
                self.assertEqual(af.check_rule(said, name, "x",
                                               owner_memory=True)[0],
                                 af.RULE_OWNER_MEMORY)

    def test_fits(self):
        self.assertEqual(af.check_rule("what do you know about me",
                                       "dossier", "Sam"), (0, None))
        self.assertEqual(af.check_rule("pull up the file on the printer",
                                       "dossier", "printer",
                                       owner_memory=True), (0, None))
        self.assertEqual(af.check_rule(
            "what did I tell you about my truck yesterday",
            "session_memory_recall", "", owner_memory=True), (0, None))
        self.assertEqual(af.check_rule("what do you know about me",
                                       "set_volume", "30",
                                       owner_memory=True), (0, None))


# ── 4. owner-self questions reach the stored facts ────────────────────────

class OwnerFactRecallTests(unittest.TestCase):
    def test_wider_owner_memory_detector(self):
        for said in ("what do i do for work", "What do I do for a living?",
                     "do you remember what i told you about my truck",
                     "what did I tell you about my truck",
                     "what do you know about my truck", "where do I work",
                     "what's my job", "what do you know about me"):
            with self.subTest(said=said):
                self.assertTrue(pr.is_owner_memory_request(said))
        for said in ("what's the weather", "tell me about trucks",
                     "what do you know about black holes"):
            with self.subTest(said=said):
                self.assertFalse(pr.is_owner_memory_request(said))

    def test_short_stems_match(self):
        lines = ["- Owner likes tea.",
                 "- Owner works as an IT technician at a small firm.",
                 "- Owner drives a pickup; his trucks are old."]
        self.assertEqual(pr.relevant_lines("what do i do for work", lines),
                         [lines[1]])
        self.assertIn(lines[2], pr.relevant_lines("tell me about my truck",
                                                  lines))
        self.assertEqual(pr._stem("working"), "work")
        self.assertEqual(pr._stem("studies"), "study")
        self.assertEqual(pr._stem("glass"), "glass")

    def test_a_command_turn_matches_whole_words_only(self):
        # v3.0.36 round 6: short stems match only on a question about him
        # (is_owner_memory_request); a command's "page" never pulls in a
        # line about "pages", while whole words still match.
        lines = ["- Owner likes tea.",
                 "- Owner wants the same footer across all pages.",
                 "- Owner keeps his notes in one notebook."]
        self.assertEqual(pr.relevant_lines("open the home page", lines), [])
        self.assertFalse(pr.is_owner_memory_request("open the home page"))
        self.assertEqual(pr.relevant_lines("open my notebook", lines),
                         [lines[2]])
        self.assertEqual(pr.relevant_lines("what's my job", [
            "- Owner has two jobs."]), ["- Owner has two jobs."])


# ── 5. JARVIS on his own memory ───────────────────────────────────────────

class SelfMemoryTests(unittest.TestCase):
    FACTS = ["Owner likes tea.", "Owner works as an IT technician."]

    def test_live_is_your_memory_full(self):
        hit = fp.match("is your memory full", memory_facts=["f"] * 120,
                       max_facts=120)
        self.assertEqual(hit.kind, "memory-capacity")
        self.assertIn("120 facts", hit.reply)
        self.assertIn("maximum of 120", hit.reply)
        self.assertIn("oldest", hit.reply)
        self.assertNotIn("no limit", hit.reply.lower())
        hit = fp.match("how full is your memory",
                       memory_facts=lambda: self.FACTS, max_facts=120)
        self.assertIn("2 facts", hit.reply)
        self.assertIn("118", hit.reply)

    def test_live_most_recent_thing_you_learned(self):
        for said in ("which of those is the most recent thing you learned",
                     "what's the most recent thing you learned about me",
                     "what's the latest thing you learned"):
            with self.subTest(said=said):
                hit = fp.match(said, memory_facts=self.FACTS,
                               max_facts=120)
                self.assertEqual(hit.kind, "memory-newest")
                self.assertIn("works as an IT technician", hit.reply)
                self.assertEqual(hit.reply.count("sir"), 1)

    def test_unknown_list_falls_through(self):
        self.assertIsNone(fp.match("is your memory full"))
        self.assertIsNone(fp.match("is your memory full",
                                   memory_facts=lambda: None, max_facts=120))
        # The PC's RAM is not his memory.
        self.assertNotEqual(getattr(fp.match(
            "how much memory is chrome using", memory_facts=self.FACTS,
            max_facts=120), "kind", ""), "memory-capacity")


class _FakeTimeline:
    def __init__(self, rows):
        self.rows = rows

    def flush(self, _t):
        pass

    def query(self, text=None, since=None, until=None, monitor=None,
              limit=20, **_kw):
        out = [r for r in self.rows
               if (since is None or r["ts"] >= since)
               and (until is None or r["ts"] <= until)
               and (not monitor or r["monitor"] == monitor)
               and (not text or text in r["title"].lower())]
        return sorted(out, key=lambda r: -r["ts"])[:limit]


class _RecallBc:
    def _recent_screen_contexts(self):
        return []

    def _turn_user_text(self):
        return "what did you see on my screen a minute ago"


class ScreenRecallTests(unittest.TestCase):
    def _recall(self, rows, question):
        from core import screen_timeline
        with mock.patch.object(screen_timeline, "get",
                               return_value=_FakeTimeline(rows)), \
                mock.patch.object(actions, "_bc", return_value=_RecallBc()):
            return actions._act_recall_screen(question)

    def test_live_a_minute_ago_gives_the_screen_as_last_recorded(self):
        now = time.time()
        rows = [{"id": 1, "ts": now - 600, "monitor": "left",
                 "process": "chrome.exe", "title": "Weekly report draft",
                 "url": "", "source": "watch", "text": ""},
                {"id": 2, "ts": now - 3 * 3600, "monitor": "left",
                 "process": "notepad.exe", "title": "Old notes", "url": "",
                 "source": "watch", "text": ""}]
        out = self._recall(rows, "what did you see on my screen a minute ago")
        self.assertIn("Weekly report draft", out)
        self.assertNotIn("Old notes", out)
        self.assertTrue(out.startswith("Recorded"))
        self.assertNotIn("I have no record of that", out)

    def test_nothing_recent_enough_is_still_no_record(self):
        now = time.time()
        rows = [{"id": 2, "ts": now - 3 * 3600, "monitor": "left",
                 "process": "notepad.exe", "title": "Old notes", "url": "",
                 "source": "watch", "text": ""}]
        out = self._recall(rows, "what did you see on my screen a minute ago")
        self.assertIn("I have no record of that", out)


# ── 6. follow-up drift ─────────────────────────────────────────────────────

class FollowUpDriftTests(unittest.TestCase):
    def test_live_float_after_critical_path_skips_window_management(self):
        _core, sections = pr.split_pc_control(prompts.PC_CONTROL_PROMPT)
        history = [
            {"role": "user", "content": "what is the critical path in "
                                        "project management"},
            {"role": "assistant", "content": "The longest chain of "
                                             "dependent tasks, sir."},
        ]
        inc, _dropped = pr.select_sections("and whats float", sections,
                                           history=history)
        self.assertNotIn("WINDOW MANAGEMENT", inc)
        inc, _dropped = pr.select_sections("move this window to the left "
                                           "monitor", sections)
        self.assertIn("WINDOW MANAGEMENT", inc)


# ── 7. math ────────────────────────────────────────────────────────────────

class MathTests(unittest.TestCase):
    H = [{"role": "user", "content": "what's 15 percent of 84"},
         {"role": "assistant", "content": "15 percent of 84 is 12.6, sir."}]

    def test_live_add_that_to_84(self):
        hit = fp.match("ok add that to 84", history=self.H)
        self.assertEqual(hit.kind, "arithmetic-followup")
        self.assertIn("96.6", hit.reply)
        self.assertNotIn("168", hit.reply)
        for said, want in (("add 84 to that", "96.6"),
                           ("that times 3", "37.8"),
                           ("divide it by 2", "6.3"),
                           ("double that", "25.2"),
                           ("subtract 2.6 from that", "10")):
            with self.subTest(said=said):
                self.assertIn(want, sm.followup_answer(said, self.H).reply)

    def test_no_clear_last_number_falls_through(self):
        h = [{"role": "assistant", "content": "Between 3 and 5 days, sir."}]
        self.assertIsNone(sm.followup_answer("add that to 84", h))
        self.assertIsNone(sm.followup_answer("add that to 84", []))
        self.assertIsNone(sm.followup_answer("add that to my list", self.H))

    def test_no_followup_maths_on_an_action_result(self):
        # Verifier 2026-12-11: "double it" after a volume reply did maths on
        # the volume level and never changed it.
        for prior_user, reply in (
                ("set the volume to 30", "Volume set to 30 percent, sir."),
                ("set a timer for 10 minutes",
                 "Timer set for 10 minutes, sir."),
                ("how many emails do I have", "You have 4 new emails, sir."),
                ("what's the temperature", "It's 41 degrees out, sir.")):
            h = [{"role": "user", "content": prior_user},
                 {"role": "assistant", "content": reply}]
            for said in ("double it", "halve that", "add five to it",
                         "that times 3"):
                with self.subTest(reply=reply, said=said):
                    self.assertIsNone(sm.followup_answer(said, h))
                    hit = fp.match(said, history=h)
                    self.assertTrue(hit is None
                                    or hit.kind != "arithmetic-followup")

    def test_followup_maths_chains_and_trusts_a_maths_turn(self):
        # A follow-up on a follow-up answer chains.
        h = self.H + [{"role": "user", "content": "ok add that to 84"},
                      {"role": "assistant",
                       "content": "12.6 plus 84 is 96.6, sir."}]
        self.assertIn("193.2", sm.followup_answer("double it", h).reply)
        # The brain's own wording after an arithmetic ask still counts.
        h = [{"role": "user", "content": "what's 12 times 8"},
             {"role": "assistant", "content": "That comes to 96, sir."}]
        self.assertIn("192", sm.followup_answer("double it", h).reply)
        # A plain reply with one number after a non-maths ask does not.
        h = [{"role": "user", "content": "how old is the eiffel tower"},
             {"role": "assistant", "content": "It is 137 years old, sir."}]
        self.assertIsNone(sm.followup_answer("double it", h))

    def test_percent_of(self):
        hit = fp.match("what's 15 percent of 84")
        self.assertEqual(hit.kind, "percent")
        self.assertIn("12.6", hit.reply)

    def test_live_usable_hosts_in_a_slash_22(self):
        hit = fp.match("how many usable hosts in a slash 22")
        self.assertEqual(hit.kind, "subnet-hosts")
        self.assertIn("1,022 usable", hit.reply)
        self.assertNotIn("2,042", hit.reply)
        for said, want in (("how many hosts are in a /24?", "254 usable"),
                           ("usable hosts in 255.255.252.0", "1,022 usable"),
                           ("how many hosts in a slash thirty",
                            "2 usable"),
                           ("how many hosts in a /32", "1 usable")):
            with self.subTest(said=said):
                self.assertIn(want, sm.subnet_answer(said).reply)
        self.assertIsNone(sm.subnet_answer("edit the hosts file in /etc"))
        self.assertIsNone(sm.subnet_answer("how many hosts in a /40"))

    def test_subnet_inventory_and_scan_requests_reach_the_brain(self):
        # Verifier 2026-12-11: these are scans / inventories for the network
        # actions, not a size question.
        for said in ("scan the hosts on 10.0.0.0/24",
                     "what ip addresses are on my 192.168.1.0/24 network",
                     "list the hosts on the /24",
                     "show me the hosts on the slash 24",
                     "how many hosts are on 10.0.0.0/24",
                     "how many hosts are on my /24 right now",
                     "ping every host in the /24",
                     "what hosts are in a /24"):
            with self.subTest(said=said):
                self.assertIsNone(sm.subnet_answer(said))
                hit = fp.match(said)
                self.assertTrue(hit is None or hit.kind != "subnet-hosts")
        for said, want in (("what's the number of usable hosts in a /26",
                            "62 usable"),
                           ("how big is a /20 in hosts", "4,094 usable"),
                           ("how many addresses in a 255.255.255.0 mask",
                            "254 usable")):
            with self.subTest(said=said):
                self.assertIn(want, sm.subnet_answer(said).reply)

    def test_live_is_1447_prime(self):
        hit = fp.match("is 1447 a prime number")
        self.assertEqual(hit.kind, "prime")
        self.assertEqual(hit.reply, "Yes, sir, 1,447 is prime.")
        self.assertIn("divisible by 3",
                      sm.prime_answer("is 1449 prime").reply)
        self.assertIn("7 times 13",
                      sm.prime_answer("is 91 a prime number or not").reply)
        self.assertIn("not prime", sm.prime_answer("is 1 prime").reply)
        self.assertIsNone(sm.prime_answer("is prime video working"))


# ── 8. the repeat tell on status reads ─────────────────────────────────────

class RepeatTellTests(unittest.TestCase):
    def setUp(self):
        import skills.banter as b
        self.b = b
        p = mock.patch.object(b, "_retry_suppress_on", return_value=False)
        p.start()
        self.addCleanup(p.stop)

    def _rows(self, text, n=2):
        now = time.time()
        return [{"ts": now - 60 * (i + 1), "text": text} for i in range(n)]

    def test_live_timer_checks_never_nag(self):
        for said in ("how much time is left on my timer",
                     "how long is left on the timer?",
                     "what's the weather like right now",
                     "what's the volume at", "what time is it now"):
            with self.subTest(said=said):
                self.assertIsNone(
                    self.b._detect_repeat_question(self._rows(said)))

    def test_status_read_exemption_is_narrow(self):
        # Verifier 2026-12-11: "the time", "print", "score", "rain" alone
        # exempted ordinary questions.
        for said in ("do you remember the time we went fishing",
                     "how do I print a pdf",
                     "what's a good credit score",
                     "why is the rain forest important"):
            with self.subTest(said=said):
                self.assertFalse(self.b._is_status_read(said))
                got = self.b._detect_repeat_question(self._rows(said))
                self.assertIsNotNone(got)
        for said in ("what's the time", "is my print done yet",
                     "how is the printer doing", "what's the score",
                     "is it going to rain today", "is it raining",
                     "what's the date today", "how's my download going"):
            with self.subTest(said=said):
                self.assertTrue(self.b._is_status_read(said))

    def test_a_real_repeat_still_counts(self):
        got = self.b._detect_repeat_question(
            self._rows("what is the capital of australia"))
        self.assertEqual(got["tell"], "repeat_question")


if __name__ == "__main__":
    unittest.main()
