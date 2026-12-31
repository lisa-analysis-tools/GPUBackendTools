"""The stage timer: the tree, the switch, threads, errors, the wait for the hardware."""

import contextlib
import copy
import io
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

import gpubackendtools
from gpubackendtools import stagetimer
from gpubackendtools.gpubackendtools import Backend, BackendMethods, _CudaBackend
from gpubackendtools.stagetimer import StageTimer, stage


class Clock:
    """Stands for the clock: time passes only when a test says so."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def pass_time(self, seconds):
        self.now += seconds


class TimerCase(unittest.TestCase):
    """Every test starts with the switch on, an empty tree and a clock that stands still."""

    mode = "on"

    def setUp(self):
        before = stagetimer.get_mode()
        self.addCleanup(stagetimer.set_mode, before)
        self.addCleanup(stagetimer.reset)
        self.addCleanup(stagetimer.set_devices, None)
        stagetimer.set_mode(self.mode)
        stagetimer.reset()
        self.clock = Clock()
        patch = mock.patch.object(stagetimer.time, "perf_counter", self.clock)
        patch.start()
        self.addCleanup(patch.stop)


class TreeTest(TimerCase):
    def _three_levels(self):
        for _ in range(2):
            with stage("move"):
                self.clock.pass_time(1.0)
                with stage("likelihood"):
                    self.clock.pass_time(2.0)
                    with stage("response"):
                        self.clock.pass_time(4.0)
                with stage("swaps"):
                    self.clock.pass_time(8.0)

    def test_a_stage_holds_the_stages_inside_it(self):
        self._three_levels()
        self.assertEqual(
            stagetimer.summary(),
            {
                "move": (30.0, 2),
                "move/likelihood": (12.0, 2),
                "move/likelihood/response": (8.0, 2),
                "move/swaps": (16.0, 2),
            },
        )

    def test_the_same_name_at_two_places_is_two_stages(self):
        with stage("a"):
            with stage("fft"):
                self.clock.pass_time(1.0)
        with stage("fft"):
            self.clock.pass_time(2.0)
        out = stagetimer.summary()
        self.assertEqual((out["a/fft"], out["fft"]), ((1.0, 1), (2.0, 1)))

    def test_the_time_of_one_block(self):
        with stage("a") as block:
            self.clock.pass_time(3.0)
        self.assertEqual(block.seconds, 3.0)

    def test_the_table(self):
        self._three_levels()
        stagetimer.add("by hand", 5.0)
        rows = [line.split("  ") for line in stagetimer.report().splitlines()]
        text = stagetimer.report()
        self.assertIn("on the host", rows[0][0])
        names = [line[45:] for line in text.splitlines()[2:]]
        self.assertEqual(
            names,
            ["move", "  swaps", "  likelihood", "    response", "    (rest)", "  (rest)", "+ by hand"],
        )
        seconds = [float(line[:12]) for line in text.splitlines()[2:]]
        self.assertEqual(seconds, [30.0, 16.0, 12.0, 8.0, 4.0, 2.0, 5.0])
        self.assertIn("53.3 %", text.splitlines()[3])  # 16 of 30: the added time is not in it

    def test_the_stages_add_up_to_their_parent_with_the_real_clock(self):
        mock.patch.stopall()
        with mock.patch.object(stagetimer.time, "perf_counter", REAL_CLOCK):
            with stage("parent"):
                for name in ("a", "b", "c"):
                    with stage(name):
                        time.sleep(0.02)
        out = stagetimer.summary()
        inside = sum(out["parent/" + name][0] for name in "abc")
        self.assertGreaterEqual(inside, 0.06)
        self.assertLessEqual(inside, out["parent"][0])
        self.assertLess(out["parent"][0] - inside, 0.005)

    def test_a_time_added_by_hand_goes_to_the_open_stage(self):
        with stage("move"):
            stagetimer.add("mark", 1.5)
            stagetimer.add("mark", 0.5, calls=3)
        self.assertEqual(stagetimer.summary()["move/+mark"], (2.0, 4))

    def test_reset_inside_an_open_stage(self):
        with stage("old"):
            stagetimer.reset()
            with stage("lost"):
                pass
        with stage("new"):
            self.clock.pass_time(1.0)
        self.assertEqual(stagetimer.summary(), {"new": (1.0, 1)})

    def test_nothing_was_measured(self):
        self.assertIn("nothing was measured", stagetimer.report())


REAL_CLOCK = time.perf_counter


class ErrorTest(TimerCase):
    def test_an_error_goes_through_and_the_place_is_right_afterwards(self):
        with self.assertRaisesRegex(RuntimeError, "in the kernel"):
            with stage("move"):
                with stage("likelihood"):
                    self.clock.pass_time(1.0)
                    raise RuntimeError("in the kernel")
        with stage("next"):
            pass
        self.assertEqual(
            stagetimer.summary(),
            {"move": (1.0, 1), "move/likelihood": (1.0, 1), "next": (0.0, 1)},
        )

    def test_an_error_of_the_wait_leaves_the_place_right(self):
        stagetimer.set_mode("exact")
        with mock.patch.object(stagetimer, "wait", side_effect=[None, OSError("GPU")]):
            with self.assertRaisesRegex(OSError, "GPU"):
                with stage("move"):
                    pass
        stagetimer.set_mode("on")
        with stage("next"):
            pass
        self.assertIn("next", stagetimer.summary())

    def test_the_wait_does_not_hide_an_error(self):
        stagetimer.set_mode("exact")
        with mock.patch.object(stagetimer, "wait", side_effect=[None, OSError("GPU")]):
            with self.assertRaisesRegex(RuntimeError, "first"):
                with stage("move"):
                    raise RuntimeError("first")


class SwitchTest(TimerCase):
    mode = "off"

    def test_off_measures_nothing(self):
        with mock.patch.object(stagetimer, "wait") as wait:
            with stage("a") as a, stage("b") as b:
                self.clock.pass_time(1.0)
            stagetimer.add("c", 1.0)
        self.assertIs(a, b)  # one object for all: nothing is made
        self.assertEqual(a.seconds, 0.0)
        self.assertEqual(stagetimer.summary(), {})
        wait.assert_not_called()

    def test_off_costs_as_much_as_a_function_call(self):
        # generous: about 0.3 microseconds on a busy laptop
        def many(n=20000):
            start = REAL_CLOCK()
            for _ in range(n):
                with stage("a"):
                    pass
            return (REAL_CLOCK() - start) / n

        self.assertLess(min(many() for _ in range(5)), 3e-6)

    def test_other_values_are_refused(self):
        for value in ("1", "yes", "", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "off, on, exact"):
                stagetimer.set_mode(value)
        self.assertEqual(stagetimer.get_mode(), "off")

    def test_it_can_change_while_a_stage_is_open(self):
        with stage("a"):
            stagetimer.set_mode("on")
            with stage("b"):
                stagetimer.set_mode("off")
                self.clock.pass_time(1.0)
        self.assertEqual(stagetimer.summary(), {"b": (1.0, 1)})

    def test_the_first_stage_asks_for_the_value(self):
        code = """
from gpubackendtools import stagetimer
asked = []
def first():
    asked.append(1)
    return "on"
stagetimer.set_first_mode(first)
assert not asked
for _ in range(2):
    with stagetimer.stage("a"):
        pass
assert asked == [1]
assert stagetimer.get_mode() == "on"
"""
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.count("stage timing"), 1)  # the table, at the end
        self.assertRegex(out.stdout, r" 2 +[\d.]+  a\n")

    def test_a_timer_of_its_own_asks_for_the_value_too(self):
        code = """
from gpubackendtools import stagetimer
stagetimer.set_first_mode(lambda: "on")
with stagetimer.StageTimer().stage("a"):
    pass
assert "a" in stagetimer.summary()
"""
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_without_the_switch_nothing_is_printed_at_the_end(self):
        code = "from gpubackendtools.stagetimer import stage\nwith stage('a'): pass"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual((out.returncode, out.stdout), (0, ""))

    @unittest.skipIf(os.name == "nt", "signals of a unix system")
    def test_the_table_when_a_queue_stops_the_script(self):
        code = """
import os, signal
from gpubackendtools import stagetimer
stagetimer.set_mode("on")
assert stagetimer.report_on_sigterm()
assert not stagetimer.report_on_sigterm()
with stagetimer.stage("a"):
    pass
with stagetimer._lock:
    os.kill(os.getpid(), signal.SIGTERM)
    while True:
        pass
"""
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
        )
        self.assertEqual(out.returncode, -signal.SIGTERM, out.stderr)
        self.assertRegex(out.stdout, r" 1 +[\d.]+  a\n")


class ThreadTest(TimerCase):
    def test_threads_have_their_own_place(self):
        both_open = threading.Barrier(2, timeout=30)

        def work():
            with stage("lane"):
                both_open.wait()
                with stage("kernel"):
                    pass
                both_open.wait()

        with stage("move"):
            threads = [threading.Thread(target=work) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            with stage("after"):
                pass
        out = stagetimer.summary()
        self.assertEqual(
            set(out), {"move", "move/after", "(threads)/lane", "(threads)/lane/kernel"}
        )
        self.assertEqual(out["(threads)/lane/kernel"][1], 2)
        self.assertIn("in other threads:", stagetimer.report())

    def test_no_call_is_lost(self):
        timer = StageTimer()
        n = 3000

        def work():
            for _ in range(n):
                with timer.stage("a"):
                    timer.count("rows")
                timer.add("b", 1.0)

        interval = sys.getswitchinterval()
        self.addCleanup(sys.setswitchinterval, interval)
        sys.setswitchinterval(1e-6)
        threads = [threading.Thread(target=work) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(stagetimer.summary()["(threads)/a"][1], 4 * n)
        self.assertEqual(stagetimer.summary()["(threads)/+b"], (4.0 * n, 4 * n))
        self.assertEqual((timer.counts["rows"], timer.stages["b"]), (4 * n, 4.0 * n))


class Hardware(Backend):
    """A backend whose work is done only when somebody waits for it."""

    def __init__(self, log):
        super().__init__("test", BackendMethods(xp=None), Backend.Feature.NONE)
        self.log = log

    def synchronize(self, devices=None):
        self.log.append(devices)


class WaitTest(TimerCase):
    mode = "exact"

    def _loaded(self, *backends):
        manager = gpubackendtools.Globals().backends_manager
        patch = mock.patch.object(manager, "_loaded", list(backends))
        patch.start()
        self.addCleanup(patch.stop)

    def test_every_boundary_waits_for_every_device(self):
        log = []
        no_wait = Backend("test", BackendMethods(xp=None), Backend.Feature.NUMPY)
        self._loaded(no_wait, Hardware(log), Hardware(log))
        stagetimer.set_devices([0, 2])
        with stage("a"):
            self.assertEqual(log, [(0, 2)])  # two backends for the same hardware: one wait
            with stage("b"):
                pass
        self.assertEqual(log, [(0, 2)] * 4)
        stagetimer.set_devices(None)
        stagetimer.wait()
        self.assertIsNone(log[-1])

    def test_a_stage_carries_the_time_of_its_own_work(self):
        case = self

        class Later(Hardware):
            left = 0.0

            def synchronize(self, devices=None):
                case.clock.pass_time(self.left)
                self.left = 0.0

        later = Later([])
        self._loaded(later)
        for mode, expected in (("exact", (5.0, 0.0)), ("on", (0.0, 5.0))):
            with self.subTest(mode=mode):
                stagetimer.set_mode(mode)
                stagetimer.reset()
                with stage("launch"):
                    later.left = 5.0
                with stage("result"):
                    later.synchronize()
                out = stagetimer.summary()
                self.assertEqual((out["launch"][0], out["result"][0]), expected)

    def test_the_table_says_how_it_was_measured(self):
        self._loaded()
        with stage("a"):
            pass
        self.assertIn("with a wait for the GPUs at every stage", stagetimer.report())
        stagetimer.set_mode("on")
        self.assertIn("partly", stagetimer.report())
        stagetimer.reset()
        with stage("a"):
            pass
        self.assertIn("without a wait", stagetimer.report())

    def test_a_cuda_backend_waits_on_each_device(self):
        log = []

        class Device:
            def __init__(self, number):
                self.number = number

            def __enter__(self):
                log.append(f"to {self.number}")

            def __exit__(self, *error):
                log.append("back")

        cuda = mock.Mock(Device=Device)
        cuda.runtime.deviceSynchronize = lambda: log.append("wait")
        backend = _CudaBackend.__new__(_CudaBackend)
        backend.xp = mock.Mock(cuda=cuda)
        backend.synchronize()
        self.assertEqual(log, ["wait"])
        log.clear()
        backend.synchronize([0, 1])
        self.assertEqual(log, ["to 0", "wait", "back", "to 1", "wait", "back"])

    def test_a_backend_is_waited_for_after_new_ones_are_registered(self):
        manager = gpubackendtools.gpubackendtools.BackendsManager()
        log = []
        with mock.patch.dict(manager._known_backends, clear=True):
            manager.add_backends({"test_a": lambda: Hardware(log)})
            backend = manager.get_backend("test_a")
            manager.add_backends({"test_b": lambda: Hardware(log)})
            self.assertEqual(manager.loaded_backends, [backend])

    def test_jax(self):
        if not gpubackendtools.has_backend("gbt_jax"):
            self.skipTest("JAX is not installed")
        import jax
        import jax.numpy as jnp

        work = jax.jit(lambda x: jnp.linalg.matrix_power(x, 60))
        x = jnp.eye(300) * 0.99
        work(x).block_until_ready()  # compile it
        out = work(x)
        gpubackendtools.get_backend("gbt_jax").synchronize()
        self.assertTrue(out.is_ready())


class StageTimerTest(TimerCase):
    def test_it_measures_with_the_switch_off(self):
        stagetimer.set_mode("off")
        with mock.patch.object(stagetimer, "wait") as wait:
            timer = StageTimer()
            with timer.stage("draw"):
                self.clock.pass_time(1.0)
                with timer.stage("sort"):
                    self.clock.pass_time(0.5)
            start = timer.start()
            self.clock.pass_time(2.0)
            start = timer.stop("draw", start)
            self.clock.pass_time(4.0)
            timer.stop("write", start)
        wait.assert_not_called()
        self.assertEqual(timer.stages, {"draw": 3.5, "sort": 0.5, "write": 4.0})
        self.assertEqual(stagetimer.summary(), {})

    def test_with_the_switch_on_it_is_part_of_the_tree(self):
        timer = StageTimer()
        with stage("move"):
            with timer.stage("draw"):
                with stage("response"):
                    self.clock.pass_time(1.0)
                timer.add("mark", 0.25)
        self.assertEqual(
            stagetimer.summary(),
            {
                "move": (1.0, 1),
                "move/draw": (1.0, 1),
                "move/draw/response": (1.0, 1),
                "move/draw/+mark": (0.25, 1),
            },
        )
        self.assertEqual(timer.stages, {"draw": 1.0, "mark": 0.25})

    def test_exact_waits_at_a_mark(self):
        stagetimer.set_mode("exact")
        with mock.patch.object(stagetimer, "wait") as wait:
            timer = StageTimer()
            timer.stop("a", timer.start())
        self.assertEqual(wait.call_count, 2)

    def test_the_line_for_a_log(self):
        timer = StageTimer()
        timer.add("a", 1.0)
        timer.add("b", 2.5)
        timer.count("rows", 7)
        timer.count("cells")
        self.assertEqual(
            timer.line(3.0),
            "total=3.000s tracked=3.500s untracked=0.000s | b=2.500s a=1.000s | cells=1 rows=7",
        )
        self.assertEqual(
            timer.line(4.0, top=("a",)).split(" | ")[0],
            "total=4.000s tracked=1.000s untracked=3.000s",
        )
        self.assertEqual(
            StageTimer().line(0.0), "total=0.000s tracked=0.000s untracked=0.000s | "
        )

    def test_an_object_that_holds_a_timer_can_be_copied(self):
        stagetimer.set_mode("exact")
        holder = {"timer": StageTimer(), "other": 1}
        with holder["timer"].stage("open"):
            holder["timer"].add("a", 1.0)
            for make in (copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))):
                new = make(holder)["timer"]
                self.assertEqual(new.stages, {"a": 1.0})
                new.add("a", 1.0)
        self.assertEqual(holder["timer"].stages["a"], 1.0)
        snapshot = holder["timer"].snapshot()
        snapshot["stages"]["a"] = 0.0
        self.assertEqual(holder["timer"].stages["a"], 1.0)


class PrintTest(TimerCase):
    def test_the_table_is_printed_only_when_there_is_one(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            stagetimer._print_report()
            self.assertEqual(out.getvalue(), "")
            stagetimer.add("a", 1.0)
            stagetimer._print_report()
        self.assertIn("+ a", out.getvalue())


if __name__ == "__main__":
    unittest.main()
