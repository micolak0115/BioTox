"""Compile the table collection and split each numbered table into its own PDF."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'work/tables'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        subprocess.run(['latexmk', '-pdf', '-halt-on-error', f'-outdir={tmp}',
                        'TablesOnly.tex'], cwd=HERE, check=True)
        combined = Path(tmp) / 'TablesOnly.pdf'
        info = subprocess.check_output(['pdfinfo', '-f', '1', '-l', '999', combined], text=True)
        sizes = re.findall(r'Page\s+\d+ size:\s+([\d.]+) x ([\d.]+)', info)
        angles = re.findall(r'Page\s+\d+ rot:\s+(-?\d+)', info)
        if (not sizes or len(sizes) != len(angles) or [int(a) for a in angles] != [90] * 4 + [0] * 5
                or any(abs(float(w) - 595.28) > 0.1 or abs(float(h) - 841.89) > 0.1 for w, h in sizes)):
            raise ValueError('Expected A4 landscape for S1–S4 and portrait for S5–S9')
        text = subprocess.check_output(['pdftotext', '-layout', combined, '-'], text=True)
        pages = {}
        for i, page in enumerate(text.rstrip('\f').split('\f'), 1):
            header = re.match(r'\s*Table (S?)(\d+):', page)
            if not header:
                raise ValueError(f'Missing table number on page {i}')
            name = f'Table_{header[1]}{int(header[2]):02d}'
            pages.setdefault(name, []).append(Path(tmp) / f'{i}.pdf')
        if set(pages) != {p.name for p in HERE.glob('Table_*') if p.is_dir()}:
            raise ValueError('Check table numbering against the publication directories')
        subprocess.run(['pdfseparate', combined, str(Path(tmp) / '%d.pdf')], check=True)
        for name, parts in pages.items():
            dest = OUT / name / f'{name}.pdf'
            dest.parent.mkdir(exist_ok=True)
            if len(parts) == 1:
                shutil.copyfile(parts[0], dest)
            else:
                subprocess.run(['pdfunite', *parts, dest], check=True)
        shutil.copyfile(combined, OUT / combined.name)


if __name__ == '__main__':
    main()
