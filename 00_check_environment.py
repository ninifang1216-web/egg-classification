# -*- coding: utf-8 -*-
"""
00_check_environment.py -- Step 0: check that all required packages are installed
====================================================
Press F5 to run this in Spyder. If anything is missing it will tell you what to install.
"""
import platform
import sys

print("Python:", sys.version.split()[0], "|", platform.python_implementation())
print("-" * 50)

# (module name, pip install name)
NEEDED = [
    ("numpy", "numpy"),
    ("cv2", "opencv-python"),          # note: imported as cv2, installed as opencv-python
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("pandas", "pandas"),
    ("joblib", "joblib"),              # usually installed together with scikit-learn
]

missing = []
for mod, pipname in NEEDED:
    try:
        m = __import__(mod)
        print("[OK]      {:<12s} {}".format(mod, getattr(m, "__version__", "")))
    except ImportError:
        print("[MISSING] {:<12s} -> please install: pip install {}".format(mod, pipname))
        missing.append(pipname)

print("-" * 50)
if missing:
    print("Install all at once: pip install " + " ".join(missing))
else:
    print("Environment ready! You can start from 01_make_sample_data.py.")