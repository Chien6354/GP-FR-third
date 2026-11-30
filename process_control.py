"""Keep each training run and its workers inside one cancellable process tree."""
import ctypes
import os
import signal
import subprocess


class _WindowsJob:
    """An unnamed kill-on-close Job Object, scoped to this runner's child only."""
    def __init__(self):
        from ctypes import wintypes as w

        class BasicLimits(ctypes.Structure):
            _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                        ("flags", w.DWORD), ("minimum_working_set", ctypes.c_size_t),
                        ("maximum_working_set", ctypes.c_size_t), ("active_processes", w.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD)]

        class IOCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in
                        ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("basic", BasicLimits), ("io", IOCounters),
                        ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                        ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]

        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        self.api.CreateJobObjectW.restype = w.HANDLE
        self.api.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        self.api.SetInformationJobObject.restype = w.BOOL
        self.api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        self.api.AssignProcessToJobObject.restype = w.BOOL
        self.api.CloseHandle.argtypes = [w.HANDLE]
        self.api.CloseHandle.restype = w.BOOL
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.basic.flags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.get_last_error()
            self.close()
            raise ctypes.WinError(error)

    def assign(self, process):
        if not self.api.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


def ignore_worker_interrupts():
    """The training parent/runner owns cancellation; workers do not handle Ctrl+C."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)


def run_training_process(command, cwd):
    job = _WindowsJob() if os.name == "nt" else None
    process = None
    assigned = False
    try:
        kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if job else {"start_new_session": True}
        process = subprocess.Popen(command, cwd=cwd, **kwargs)
        if job:
            job.assign(process)
            assigned = True
        while True:
            try:
                code = process.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                pass
        if code in (130, -signal.SIGINT, 0xC000013A, -1073741510):
            raise KeyboardInterrupt
        return code
    finally:
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        previous_break = None
        if hasattr(signal, "SIGBREAK"):
            previous_break = signal.signal(signal.SIGBREAK, signal.SIG_IGN)
        try:
            if job:
                if process is not None and not assigned:
                    # Assignment failed/interrupted: still clean up the just-created tree.
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                job.close()  # Closes the whole tree, including Pool grandchildren.
            elif process is not None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if process is not None:
                process.wait()
        finally:
            signal.signal(signal.SIGINT, previous)
            if previous_break is not None:
                signal.signal(signal.SIGBREAK, previous_break)


def raise_interrupt(signum, frame):
    raise KeyboardInterrupt
