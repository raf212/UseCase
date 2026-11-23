
import os
import sys
from pathlib import Path

ROOT = Path("../../..").resolve()

# Locate SuperNovaBind.pyd
sys.path.insert(0, str(ROOT))

# Locate AdaptiveCpp runtime DLLs
dll = os.add_dll_directory(
    str(ROOT / "build-acpp-windows")
)

import SuperNovaBind as sn

print("SuperNova loaded successfully!")
print(sn.__file__)