"""Use the shared Figure 5 gene ranking and renderer with the Figure S6 panel list."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    item = Path(__file__).resolve().parents[1]
    renderer = item.parent / "Figure_05" / "script" / "draw.py"
    runpy.run_path(str(renderer))["draw"](item)
