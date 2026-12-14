#!/usr/bin/env python3
"""Bounded local integrity checks for the shareable submission, without network."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def main():
    records = json.loads((ROOT / 'implementation/SOURCE_MANIFEST.json').read_text())['files']
    for record in records:
        path = ROOT / record['destination']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256'], record['destination']
    # Parse source but never import historical launchers or GPU dependencies.
    count = 0
    for folder in ('src', 'scripts', 'tests', 'implementation'):
        for path in (ROOT / folder).rglob('*.py'):
            ast.parse(path.read_text(), filename=str(path))
            count += 1
    missing = []
    docs = [ROOT / 'README.md', ROOT / 'THIRD_PARTY.md', ROOT / 'implementation/README.md']
    docs += list((ROOT / 'docs').glob('*.md'))
    docs += [ROOT / 'data/README.md', ROOT / 'results/source_reports/README.md']
    for path in docs:
        for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', path.read_text()):
            link = link.split('#', 1)[0].split(' "', 1)[0]
            if not link or re.match(r'[A-Za-z][A-Za-z0-9+.-]*:', link):
                continue
            if not (path.parent / link).exists():
                missing.append((str(path.relative_to(ROOT)), link))
    assert not missing, f'Broken local documentation links: {missing}'
    suspects = []
    patterns = [r'ghp_[A-Za-z0-9]{30,}', r'github_pat_[A-Za-z0-9_]{40,}',
                r'sk-proj-[A-Za-z0-9_-]{30,}', r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----']
    for folder in ('src', 'scripts', 'tests', 'implementation', 'configs', 'data', 'docs'):
        for path in (ROOT / folder).rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.json', '.md', '.txt', '.sh', '.yml', '.csv'):
                text = path.read_text(errors='replace')
                if any(re.search(pattern, text) for pattern in patterns):
                    suspects.append(str(path.relative_to(ROOT)))
    assert not suspects, f'Potential credential material, review before publishing: {suspects}'
    print(json.dumps(dict(status='PASS', archived_source_hashes=len(records),
                          python_sources_parsed=count, checked_documents=len(docs),
                          broken_document_links=0, credential_pattern_matches=0), indent=2))


if __name__ == '__main__':
    main()
