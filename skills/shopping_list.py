"""
Shopping list + untimed reminders.

Actions added:
  add_reminder, <what>            a reminder that names NO time: goes on the
                                  reminders list. Says where it went. If the
                                  text is about buying something it goes on
                                  the shopping list instead.
  show_reminders_list             read the reminders list back
  list_reminders                  every reminder: alarms made from a
                                  remind-me ask, running timers, the reminders
                                  list and the shopping items a remind-me put
                                  there
  remove_reminder_item, <item>    take one reminder off (the reminders list,
                                  then a timer, then the shopping list)
  clear_reminders_list            empty the reminders list (a .bak is kept)
  add_shopping_item, <a, b, c>    add items to the shopping list
  show_shopping_list              read the list back
  remove_shopping_item, <item>    take one item off
  clear_shopping_list             empty the list (a .bak copy is kept)

"Remind me to buy milk" (no time) lands on the shopping list; any other
reminder with no time lands on the reminders list; a reminder WITH a time stays
a timer / schedule. The reminders list is its own file (data/reminders_list.json),
NEVER jarvis_todo.md: that is the developer task queue the overnight upgrade
pipeline reads as coding tasks, and "the to-do list" already names it by voice. The grammar lives in core/untimed_reminders.py; the monolith
routes whole-utterance requests here without the model, and the prompt teaches
the model the same actions for the phrasings the grammar misses.

Every reply says where the item went, and a failed save says so instead of
claiming success. State: data/shopping_list.json (core.paths, so a staging
process or a test never touches the live file).
"""
from __future__ import annotations

import re

from core import untimed_reminders as _ur

# The replies are finished sentences that say where the item went: spoken
# verbatim (bobert_companion._collect_skill_speak_sets), never re-worded.
SPEAK_VERBATIM_ACTIONS = ("add_reminder", "add_shopping_item",
                          "show_shopping_list", "remove_shopping_item",
                          "clear_shopping_list", "show_reminders_list",
                          "remove_reminder_item", "clear_reminders_list",
                          "list_reminders")


def _count_words(n: int) -> str:
    return f"{n} item" + ("" if n == 1 else "s")


# "in 20 minutes" / "after half an hour" / "within 2 hours": a relative time
# the timer skill can parse (seconds to days; weeks / months / "tomorrow" are
# left to the list, as before).
_RELATIVE_DURATION_RE = re.compile(
    rf"\b(?:in|after|within)\s+({_ur._NUM}\s*"
    r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)"
    r"(?:\s+and\s+a\s+half)?)\b", re.IGNORECASE)
# His words (or the argument) name a timer: remove_reminder_item tries a
# running timer's label before the list.
_TIMER_WORD_RE = re.compile(r"\btimers?\b", re.IGNORECASE)
# set_timer's no-duration path calls add_reminder; never loop between them.
_redirecting = [False]


def _said_now() -> str:
    try:
        from core.owner_turn import current_owner_utterance
        return current_owner_utterance() or ""
    except Exception:
        return ""


def register(actions: dict) -> None:
    def _timed_reminder(task: str) -> str:
        """Owner decision 2026-12-11, "timed reminders stay as timers": when
        his own words this turn named a relative time ("remind me in 20
        minutes to check the laundry") but the model sent add_reminder with
        the time dropped (live 13:43 / 13:44), set a labelled timer instead
        of an untimed list item. "" when nothing was redirected. Never
        raises."""
        if _redirecting[0]:
            return ""
        set_timer = actions.get("set_timer")
        if not callable(set_timer):
            return ""
        try:
            m = _RELATIVE_DURATION_RE.search(_said_now())
            if not m:
                return ""
            duration = re.sub(r"\s+", " ", m.group(1)).strip()
            _redirecting[0] = True
            try:
                res = set_timer(f"{duration} | {task}")
            finally:
                _redirecting[0] = False
            hit = re.match(r"(?:timer #(\d+) set|replaced timer #\d+ with "
                           r"timer #(\d+))", str(res or ""))
            if not hit:
                return ""
            tid = hit.group(1) or hit.group(2)
            label = re.search(r": '(.*)'$", str(res))
            # Spoken verbatim: words, never "20m" (TTS reads "metres"), and
            # only the label the timer really kept.
            what = f": {label.group(1)}" if label else ""
            return (f"Timer {tid} set, sir - I'll remind you in "
                    f"{duration}{what}.")
        except Exception as e:
            print(f"  [reminders] timed redirect failed: {type(e).__name__}")
            return ""

    def add_shopping_item(args: str = "", via: str = "") -> str:
        raw = (args or "").strip()
        if not raw:
            return ("What should I add to your shopping list, sir? Say "
                    "'add milk to my shopping list'.")
        texts = _ur._split_items(raw) or [raw]
        try:
            added, dup = _ur.add_items(texts, via=via)
        except Exception as e:
            return (f"I couldn't save your shopping list, sir "
                    f"({type(e).__name__}) - nothing was added.")
        if not added and dup:
            return (f"{_ur.spoken_join(dup).capitalize()} "
                    f"{'is' if len(dup) == 1 else 'are'} already on your "
                    f"shopping list, sir.")
        if not added:
            return "I didn't catch an item to add, sir."
        line = f"Added {_ur.spoken_join(added)} to your shopping list, sir."
        if dup:
            line += (f" {_ur.spoken_join(dup).capitalize()} "
                     f"{'was' if len(dup) == 1 else 'were'} already there.")
        return line

    def show_shopping_list(_: str = "") -> str:
        items = [i["text"] for i in _ur.load_items()]
        if not items:
            return "Your shopping list is empty, sir."
        return (f"Your shopping list has {_count_words(len(items))}, sir: "
                f"{_ur.spoken_join(items)}.")

    def remove_shopping_item(args: str = "") -> str:
        what = (args or "").strip()
        if not what:
            return "Which item should I take off your shopping list, sir?"
        if what.lower() in _ur._ALL_WORDS:
            return clear_shopping_list("")
        try:
            removed, candidates = _ur.remove_matching(what)
        except Exception as e:
            return (f"I couldn't update your shopping list, sir "
                    f"({type(e).__name__}) - nothing was removed.")
        if removed:
            return f"Took {removed} off your shopping list, sir."
        if candidates:
            return (f"More than one item matches '{what}', sir: "
                    f"{_ur.spoken_join(candidates)}. Which one?")
        return f"I don't see '{what}' on your shopping list, sir."

    def clear_shopping_list(_: str = "") -> str:
        try:
            n = _ur.clear_all()
        except Exception as e:
            return (f"I couldn't clear your shopping list, sir "
                    f"({type(e).__name__}) - it's unchanged.")
        if not n:
            return "Your shopping list was already empty, sir."
        return f"Cleared your shopping list, sir - {_count_words(n)} removed."

    def add_reminder(args: str = "") -> str:
        """A reminder with no time. Shopping goes to the shopping list, the
        rest to the reminders list - never to a timer, never to the
        developer queue."""
        task = (args or "").strip(" ,.")
        if not task:
            return ("What should I remind you about, sir? Say 'remind me to "
                    "call the dentist', or give me a time and I'll set a "
                    "timer.")
        timed = _timed_reminder(task)
        if timed:
            return timed
        items = _ur.shopping_items(task)
        if items:
            # Marked, so "what's on my reminders list" names it (live
            # 2026-12-11: it said the list was empty).
            return add_shopping_item(", ".join(items), via="reminder")
        try:
            added, dup = _ur.add_items([task], name=_ur.REMINDERS_LIST)
        except Exception as e:
            return (f"I couldn't save that to your reminders list, sir "
                    f"({type(e).__name__}) - nothing was saved.")
        if not added and dup:
            return f"That's already on your reminders list, sir: {dup[0]}."
        if not added:
            return "I didn't catch what to remind you about, sir."
        return (f"Added to your reminders list, sir: {added[0]}. You gave me "
                f"no time, so I won't alert you.")

    def _from_reminders() -> list:
        """The shopping items a remind-me ask filed ("remind me to buy zip
        ties"), oldest first."""
        return [i["text"] for i in _ur.load_items()
                if i.get("via") == "reminder"]

    def _shopping_tail(shop: list) -> str:
        if not shop:
            return ""
        return (f"When you asked me to remind you to buy "
                f"{_ur.spoken_join(shop)}, I put "
                f"{'it' if len(shop) == 1 else 'them'} on your shopping "
                f"list.")

    def show_reminders_list(_: str = "") -> str:
        items = [i["text"] for i in _ur.load_items(_ur.REMINDERS_LIST)]
        tail = _shopping_tail(_from_reminders())
        if not items:
            head = "Your reminders list is empty, sir."
        else:
            head = (f"Your reminders list has {_count_words(len(items))}, "
                    f"sir: {_ur.spoken_join(items)}.")
        return f"{head} {tail}".strip()

    def list_reminders(_: str = "") -> str:
        """Every reminder he has, read from the stores (never from chat
        memory): the alarms made from a remind-me ask (they ring), the
        running timers, the reminders list, and the shopping items a
        remind-me put there. Live 2026-12-11: "what reminders do I have"
        read only the timers, and "what did I ask you to remind me about"
        was answered from memory with an item already removed."""
        parts = []
        try:
            fn = getattr(actions.get("list_alarms"), "reminder_items", None)
            rings = list(fn() or []) if callable(fn) else []
        except Exception:
            rings = []
        if rings:
            parts.append(f"Timed, and they ring: {_ur.spoken_join(rings)}.")
        try:
            lt = actions.get("list_timers")
            tline = str(lt("") or "").strip() if callable(lt) else ""
        except Exception:
            tline = ""
        if tline and not re.match(r"(?:no timers|there are no timers|"
                                  r"i could not|i couldn't)", tline, re.I):
            parts.append(tline[:1].upper() + tline[1:])
        items = [i["text"] for i in _ur.load_items(_ur.REMINDERS_LIST)]
        if items:
            parts.append(f"On your reminders list: "
                         f"{_ur.spoken_join(items)}.")
        tail = _shopping_tail(_from_reminders())
        if tail:
            parts.append(tail)
        if not parts:
            return ("You have no reminders, sir: nothing timed, no timers "
                    "running, and your reminders list is empty.")
        return "Your reminders, sir. " + " ".join(parts)

    def remove_reminder_item(args: str = "") -> str:
        what = (args or "").strip()
        if not what:
            return "Which reminder should I take off your list, sir?"
        if what.lower() in _ur._ALL_WORDS:
            return clear_reminders_list("")
        # A running timer's label too (live 2026-12-11: "cancel the laundry
        # reminder" came here while the laundry reminder was a TIMER, and
        # nothing was cancelled). cancel_timer.by_label (skills/timer.py)
        # returns None when no timer matches; without it this is a no-op.
        # The LIST comes first (review 2026-12-11: a list item and a timer
        # sharing words cancelled the timer and left the item) unless his
        # words or the argument say "timer".
        def _timer_hit():
            try:
                by_label = getattr(actions.get("cancel_timer"), "by_label",
                                   None)
                hit = by_label(what) if callable(by_label) else None
            except Exception:
                hit = None
            return hit if isinstance(hit, str) and hit else None

        if _TIMER_WORD_RE.search(what) or _TIMER_WORD_RE.search(_said_now()):
            hit = _timer_hit()
            if hit:
                return hit
        try:
            removed, candidates = _ur.remove_matching(
                what, name=_ur.REMINDERS_LIST)
        except Exception as e:
            return (_timer_hit()
                    or f"I couldn't update your reminders list, sir "
                       f"({type(e).__name__}) - nothing was removed.")
        if removed:
            return f"Took '{removed}' off your reminders list, sir."
        if candidates:
            return (f"More than one reminder matches '{what}', sir: "
                    f"{_ur.spoken_join(candidates)}. Which one?")
        hit = _timer_hit()
        if hit:
            return hit
        # "Remind me to buy X" filed X on the SHOPPING list (live
        # 2026-12-11: "take zip ties off my reminders" found nothing). Only
        # items a remind-me filed there: milk he added himself stays put.
        try:
            removed, candidates = _ur.remove_matching(what, via="reminder")
        except Exception:
            removed, candidates = None, []
        if removed:
            return (f"Took {removed} off your shopping list, sir - that's "
                    f"where your reminder to buy it went.")
        if candidates:
            return (f"More than one item on your shopping list matches "
                    f"'{what}', sir: {_ur.spoken_join(candidates)}. Which "
                    f"one?")
        return f"I don't see '{what}' on your reminders list, sir."

    def clear_reminders_list(_: str = "") -> str:
        try:
            n = _ur.clear_all(name=_ur.REMINDERS_LIST)
        except Exception as e:
            return (f"I couldn't clear your reminders list, sir "
                    f"({type(e).__name__}) - it's unchanged.")
        if not n:
            return "Your reminders list was already empty, sir."
        return f"Cleared your reminders list, sir - {_count_words(n)} removed."

    actions["add_shopping_item"] = add_shopping_item
    actions["show_shopping_list"] = show_shopping_list
    actions["remove_shopping_item"] = remove_shopping_item
    actions["clear_shopping_list"] = clear_shopping_list
    actions["add_reminder"] = add_reminder
    actions["show_reminders_list"] = show_reminders_list
    actions["remove_reminder_item"] = remove_reminder_item
    actions["list_reminders"] = list_reminders
    actions["clear_reminders_list"] = clear_reminders_list
