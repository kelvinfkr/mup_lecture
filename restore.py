"""Reassemble the original files locally with Python 3. No dependencies."""
import hashlib
import io
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parent
parts = root / 'parts'
names = ['Scale-Classroom.html','Scale-Classroom-Guide.pdf',
         'Optimizers-2026-Scale.pdf','Optimizers-2026-Scale-TeX.zip']
checks = {name: digest for digest, name in
          (line.split('  ', 1) for line in (parts / 'SHA256SUMS').read_text().splitlines())}
for prefix, name, count in zip('HGPT', names, (23,39,12,17)):
    dest = root / name
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != checks[name]:
            raise SystemExit(f'Existing file differs. Move it aside before restoring {name}')
        print(f'Already verified: {name}')
        continue
    buf = io.BytesIO()
    for i in range(1, count+1):
        buf.write((parts / f'{prefix}.zip.{i:03d}').read_bytes())
    with zipfile.ZipFile(buf) as archive:
        raw = archive.read(name)
    if hashlib.sha256(raw).hexdigest() != checks[name]:
        raise SystemExit(f'Checksum mismatch: {name}')
    with dest.open('xb') as out:
        out.write(raw)
    print(f'Verified: {name}')
