"""Build a lightweight replay archive exclusively from checksummed release files."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / 'work' / 'BioTox-CPU.zip'
    output.parent.mkdir(exist_ok=True)
    manifest = (ROOT / 'SHA256SUMS').read_bytes()
    with TemporaryDirectory(dir=output.parent) as tmp:
        archive = Path(tmp) / output.name
        with ZipFile(archive, 'w', ZIP_DEFLATED, compresslevel=3) as bundle:
            bundle.writestr('BioTox/SHA256SUMS', manifest)
            for line in manifest.decode().splitlines():
                expected, name = line.split('  ', 1)
                path = Path(name)
                if (path.is_absolute() or '..' in path.parts or
                        path.parts[0] in {'backup', 'work', 'manuscript', '.git', '.venv'}):
                    raise ValueError(f'Unexpected release path: {name}')
                if path.suffix in {'.pt', '.pth', '.safetensors'}:
                    continue
                data = (ROOT / path).read_bytes()
                if sha256(data).hexdigest() != expected:
                    raise ValueError(f'Checksum mismatch: {name}')
                bundle.writestr('BioTox/' + name, data)
        with ZipFile(archive) as bundle:
            if bundle.testzip() is not None:
                raise ValueError('Archive integrity check failed')
        archive.replace(output)
    print(output)


if __name__ == '__main__':
    main()
