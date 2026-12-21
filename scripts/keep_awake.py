"""Keep Windows from sleeping until a queue console log says "finished" (max 12 h).

Usage (detached, so it outlives the shell):  pythonw scripts/keep_awake.py logs/queue/<queue>_console.txt
"""
import ctypes
import pathlib
import sys
import time

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
log = pathlib.Path(sys.argv[1])
ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
t0 = time.time()
while time.time() - t0 < 12 * 3600:
    if log.exists() and "finished" in log.read_text(errors="replace"):
        break
    time.sleep(30)
ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
