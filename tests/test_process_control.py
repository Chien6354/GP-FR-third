import ctypes
import io
import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import evalGP_fgp
import process_control
import run_sampling_experiments as runner


def is_running(pid):
    if os.name == "nt":
        from ctypes import wintypes as w
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        api.OpenProcess.restype = w.HANDLE
        api.GetExitCodeProcess.argtypes = [w.HANDLE, ctypes.POINTER(w.DWORD)]
        api.GetExitCodeProcess.restype = w.BOOL
        api.CloseHandle.argtypes = [w.HANDLE]
        handle = api.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = w.DWORD()
            return bool(api.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            api.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


class ProcessControlTests(unittest.TestCase):
    def test_interrupt_kills_training_and_real_grandchild(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            ready = Path(folder).resolve() / "pids.json"
            script = (
                "import json,os,pathlib,signal,subprocess,sys,time;"
                "signal.signal(signal.SIGINT,signal.SIG_IGN);"
                "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']);"
                "pathlib.Path(sys.argv[1]).write_text(json.dumps([os.getpid(),child.pid]));"
                "time.sleep(60)"
            )
            original_wait = subprocess.Popen.wait
            interrupted = False
            def interrupt_wait(process, timeout=None):
                nonlocal interrupted
                if timeout is not None and ready.exists() and not interrupted:
                    # Exercise exactly the KeyboardInterrupt path used by Ctrl+C.
                    interrupted = True
                    raise KeyboardInterrupt
                return original_wait(process, timeout)
            with mock.patch.object(subprocess.Popen, "wait", interrupt_wait):
                with self.assertRaises(KeyboardInterrupt):
                    process_control.run_training_process([sys.executable, "-c", script, str(ready)], Path.cwd())
            self.assertTrue(interrupted)
            pids = json.loads(ready.read_text())
            deadline = time.monotonic() + 5
            while any(is_running(pid) for pid in pids) and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertFalse(any(is_running(pid) for pid in pids), f"Processes survived: {pids}")

    def test_normal_exit_returns_child_code(self):
        self.assertEqual(process_control.run_training_process(
            [sys.executable, "-c", "raise SystemExit(7)"], Path.cwd()), 7)

    def test_batch_interrupt_does_not_schedule_next_group_or_seed(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            arguments = ["runner", "--output_root", folder, "--groups", "A", "B", "--seeds", "1", "2"]
            with mock.patch.object(sys, "argv", arguments), \
                 mock.patch.object(runner, "run_training_process", side_effect=KeyboardInterrupt) as launch, \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(), 130)
            self.assertEqual(launch.call_count, 1)
            command = launch.call_args.args[0]
            self.assertEqual(command[command.index("--num_processes") + 1], "10")

    def test_child_interrupt_exit_also_stops_batch(self):
        with self.assertRaises(KeyboardInterrupt):
            process_control.run_training_process([sys.executable, "-c", "raise SystemExit(130)"], Path.cwd())

    def test_partial_checkpoint_write_preserves_previous_generation(self):
        with tempfile.TemporaryDirectory(dir=".") as folder:
            path = Path(folder) / "checkpoint.pkl"
            evalGP_fgp.save_checkpoint({"generation": 4}, path)
            def interrupted_dump(payload, handle):
                handle.write(b"partial pickle")
                raise KeyboardInterrupt
            with mock.patch.object(evalGP_fgp.pickle, "dump", interrupted_dump):
                with self.assertRaises(KeyboardInterrupt):
                    evalGP_fgp.save_checkpoint({"generation": 5}, path)
            with path.open("rb") as handle:
                self.assertEqual(pickle.load(handle)["generation"], 4)
            evalGP_fgp.save_checkpoint({"generation": 5}, path)
            with path.open("rb") as handle:
                self.assertEqual(pickle.load(handle)["generation"], 5)
            self.assertFalse(path.with_suffix(".pkl.tmp").exists())


if __name__ == "__main__":
    unittest.main()
