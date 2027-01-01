"""Offline file checks. Run after adding the team-authored report."""
from pathlib import Path
import hashlib
import json
import audit

root = Path(__file__).resolve().parent

def check():
    needed = ['README.md', 'submission.py', 'requirements.txt', 'report.pdf',
              'benchmark/setup_t4.py', 'benchmark/requirements-t4.txt',
              'benchmark/requirements.txt', 'results/practice.json',
              'results/validation.json', 'results/measurements.csv']
    missing = [name for name in needed if not (root / name).is_file()]
    if missing:
        raise SystemExit('Missing files — ' + ', '.join(missing))
    if not (root / 'report.pdf').read_bytes().startswith(b'%PDF-'):
        raise SystemExit('Check the PDF export.')
    data = json.loads((root / 'results/validation.json').read_text())
    if data.get('status') != 'pass' or data.get('guards') != {'burst':True,'pressure':True}:
        raise SystemExit('Validation incomplete or local guards failed.')
    for name in ('submission.py','practice.py','review.py','audit.py','validate.py',
                 'public-inputs.json','public_oracle.json'):
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != data['hashes'][name]:
            raise SystemExit('Source or fixture changed since validation — ' + name)
    audit.audit()
    print('Local file checks passed. Manually check the PDF pages, contents, links and public commit.')

if __name__ == '__main__':
    check()
