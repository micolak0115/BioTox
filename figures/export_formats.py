"""Export one PNG, losslessly compressed TIFF and EPS per publication PDF page."""
import argparse
from pathlib import Path
import re
import subprocess


def export(pdf):
    info = subprocess.check_output(["pdfinfo", pdf], text=True)
    pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M)[1])
    for page in range(1, pages + 1):
        stem = pdf.with_suffix("") if pages == 1 else pdf.with_name(f"{pdf.stem}_p{page:02d}")
        selection = ["-f", str(page), "-l", str(page)]
        for fmt, flags in [("png", []), ("tiff", ["-tiffcompression", "deflate"])]:
            subprocess.run(["pdftocairo", *selection, "-singlefile", "-r", "600",
                            "-" + fmt, *flags, pdf, stem], check=True)
            if fmt == "tiff":
                stem.with_suffix(".tif").replace(stem.with_suffix(".tiff"))
        subprocess.run(["pdftops", *selection, "-eps", "-r", "600", pdf,
                        stem.with_suffix(".eps")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="+", type=Path)
    for path in parser.parse_args().pdf:
        export(path)
