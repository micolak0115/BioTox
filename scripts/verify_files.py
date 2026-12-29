"""Check every tracked payload listed in SHA256SUMS, including LFS payloads when present."""
import argparse
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--skip-lfs', action='store_true', help='Skip neural weights only')
args = parser.parse_args()
skip = count = 0
bad = []
for line in (root/'SHA256SUMS').read_text().splitlines():
    expected,path = line.split('  ',1)
    source = root/path
    if args.skip_lfs and source.suffix in ('.pt','.pth','.safetensors'):
        skip += 1
        continue
    if not source.is_file():
        bad.append(path)
        continue
    h = hashlib.sha256()
    with source.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    if h.hexdigest()!=expected:
        bad.append(path)
    count += 1
if bad:
    raise SystemExit('Missing or changed files. For LFS pointers run git lfs pull.\n'+'\n'.join(bad))
print(f'PASS. Verified {count} files. Skipped {skip} neural weights.')
