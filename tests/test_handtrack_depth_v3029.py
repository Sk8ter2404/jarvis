"""core/handtrack_depth.py - the v3.0.29 Kinect feed changes. FAKES ONLY (a fake
bridge, a fake colour writer, a fake depth segment, a fake clock); nothing here
opens a Kinect, a camera or a real shared-memory segment.

  * the colour frame is asked for SMALL (get_color_small 640x360, flipped by
    the bridge) instead of a 1080p copy + a mirror copy; a bridge without it
    keeps the old path;
  * the '[kinect] colour 30s' delivery line is driven from the feed while the
    tracker runs;
  * with HAND_TRACK_KINECT_PUBLISHER on and the child's heartbeat fresh, the
    feed writes NO colour (one writer) and keeps the depth plane, stamped
    with the segment's colour seq; off (the default) the heartbeat is never
    even read.
"""
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    import numpy as np
except Exception:                                    # pragma: no cover
    np = None

from core import handtrack_depth as hd  # noqa: E402
from core import handtrack_frames as hf  # noqa: E402
from tests.test_handtrack_depth import (Clock, FakeBridge, FakeFrames,  # noqa: E402
                                        FakeShm)


class SmallBridge(FakeBridge):
    def __init__(self):
        super().__init__()
        self.small = np.full((360, 640, 3), 5, np.uint8)
        self.stats_calls = 0

    def get_color_small(self, width=640, height=360, mirror=True, require_new=False):
        self.calls.append(("small", width, height, mirror))
        return self.small

    def log_colour_stats_if_due(self):
        self.stats_calls += 1
        return ""


def make(bridge=None, depth=False, publisher_on=False, hb=None, seg_seq=None):
    clock = Clock()
    br = bridge or SmallBridge()
    fr = FakeFrames(active=True)
    dw = hd.DepthWriter(shm_factory=FakeShm, shm_name="jv_depth_v3029")
    reads = []

    def publisher():
        reads.append(1)
        return hb[0] if hb else None
    feed = hd.KinectFeed(bridge=br, frames=fr, depth_writer=dw, clock=clock,
                         setting=lambda: "kinect", depth_on=lambda: depth,
                         publisher=publisher, publisher_on=lambda: publisher_on,
                         segment_seq=seg_seq or (lambda: 4321))
    return feed, br, fr, dw, clock, reads


@unittest.skipIf(np is None, "needs numpy")
class SmallFrameTests(unittest.TestCase):
    def test_the_publish_size_is_what_the_writer_would_make_of_1080p(self):
        self.assertEqual(hf.fit_size(hd.COLOR_W, hd.COLOR_H), (hd.PUB_W, hd.PUB_H))

    def test_the_feed_asks_the_bridge_for_the_small_flipped_frame(self):
        feed, br, fr, _dw, _c, _r = make()
        self.assertEqual(feed.step(), "")
        self.assertIn(("small", 640, 360, hd.KINECT_COLOR_MIRRORED), br.calls)
        self.assertNotIn(("color", False), br.calls)              # no 1080p copy
        self.assertIs(fr.published[0], br.small)                  # handed on as is
        self.assertEqual(fr.sources, [hd._SOURCE_KINECT])

    def test_a_bridge_without_it_keeps_the_old_path(self):
        feed, br, fr, _dw, _c, _r = make(bridge=FakeBridge())
        br.color[:, 0] = 200                                      # left column
        self.assertEqual(feed.step(), "")
        self.assertEqual(int(fr.published[0][0, -1, 0]), 200)     # flipped back

    def test_no_small_frame_is_no_publish(self):
        br = SmallBridge()
        br.small = None
        feed, _br, fr, _dw, _c, _r = make(bridge=br)
        self.assertEqual(feed.step(), "no colour frame")
        self.assertEqual(fr.published, [])

    def test_the_delivery_line_is_driven_while_the_tracker_runs(self):
        feed, br, fr, _dw, clock, _r = make()
        feed.step()
        clock.t += 0.001
        feed.step()                                               # rate cap
        self.assertEqual(br.stats_calls, 2)
        fr._active = False
        feed.step()                                               # tracker away
        self.assertEqual(br.stats_calls, 2)


@unittest.skipIf(np is None, "needs numpy")
class PublisherHandOffTests(unittest.TestCase):
    def test_off_by_default_and_the_heartbeat_is_never_read(self):
        from core import config
        self.assertIs(config.HAND_TRACK_KINECT_PUBLISHER, False)
        feed, br, fr, _dw, _c, reads = make(publisher_on=False,
                                            hb=[{"age_s": 0.1, "publishing": True}])
        self.assertEqual(feed.step(), "")
        self.assertEqual(reads, [])
        self.assertEqual(len(fr.published), 1)

    def test_a_feeding_publisher_means_no_colour_from_jarvis(self):
        hb = [{"age_s": 0.3, "publishing": True}]
        feed, br, fr, dw, clock, reads = make(publisher_on=True, hb=hb, depth=True)
        self.assertEqual(feed.step(), "publisher")
        self.assertEqual(fr.published, [])                        # one writer
        self.assertFalse(any(c[0] in ("small", "color") for c in br.calls
                             if isinstance(c, tuple)))
        self.assertEqual(feed.depth_frames, 1)                    # depth stays in-process
        hdr = hd.unpack_header(dw._shm.buf)
        self.assertEqual(hdr["color_seq"], 4321)                  # the segment's seq
        self.assertTrue(feed.status()["publisher"])
        clock.t += 0.01
        self.assertEqual(feed.step(), "publisher")
        self.assertEqual(len(reads), 1)                           # heartbeat cached 0.5 s
        self.assertEqual(feed.depth_frames, 1)                    # depth keeps its pace

    def test_a_stale_or_idle_publisher_hands_back_to_jarvis(self):
        hb = [{"age_s": 5.0, "publishing": True}]
        feed, br, fr, _dw, clock, _r = make(publisher_on=True, hb=hb)
        self.assertEqual(feed.step(), "")
        hb[0] = {"age_s": 0.2, "publishing": False}
        clock.t += 1.0
        br.color_clock += 1
        self.assertEqual(feed.step(), "")
        self.assertEqual(len(fr.published), 2)

    def test_takeover_within_one_check_after_the_child_stops(self):
        hb = [{"age_s": 0.1, "publishing": True}]
        feed, br, fr, _dw, clock, _r = make(publisher_on=True, hb=hb)
        self.assertEqual(feed.step(), "publisher")
        hb[0] = None                                              # child gone
        clock.t += hd.PUBLISHER_CHECK_S
        self.assertEqual(feed.step(), "")
        self.assertEqual(len(fr.published), 1)

    def test_no_depth_without_an_open_runtime(self):
        hb = [{"age_s": 0.1, "publishing": True}]
        feed, br, _fr, _dw, _c, _r = make(publisher_on=True, hb=hb, depth=True)
        br.open = False
        self.assertEqual(feed.step(), "publisher")
        self.assertEqual(feed.depth_frames, 0)


class HeartbeatFileTests(unittest.TestCase):
    def test_read_and_judge(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, hd.PUBLISHER_FILE_NAME)
            self.assertIsNone(hd.read_publisher_heartbeat(p))
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"publishing": True, "fps": 29.9}, f)
            hb = hd.read_publisher_heartbeat(p)
            self.assertTrue(hb["publishing"])
            self.assertLess(hb["age_s"], 5.0)
            self.assertTrue(hd.publisher_feeding(hb))
            later = hd.read_publisher_heartbeat(p, wall=lambda: time.time() + 10)
            self.assertFalse(hd.publisher_feeding(later))
            with open(p, "w", encoding="utf-8") as f:
                f.write("[1, 2")
            self.assertIsNone(hd.read_publisher_heartbeat(p))
        for bad in (None, {}, {"age_s": "x", "publishing": True}, ["x"],
                    {"age_s": 0.1, "publishing": False}):
            self.assertFalse(hd.publisher_feeding(bad))

    def test_the_path_is_in_data(self):
        p = hd.publisher_heartbeat_path()
        self.assertEqual(os.path.basename(p), ".handtrack_kinect_pub")
        self.assertEqual(os.path.basename(os.path.dirname(p)), "data")

    def test_segment_seq_reader_never_raises(self):
        read = hd._segment_seq_reader()
        with mock.patch("multiprocessing.shared_memory.SharedMemory",
                        side_effect=FileNotFoundError("no segment")):
            self.assertEqual(read(), 0)
        read.close()


if __name__ == "__main__":
    unittest.main()
