#!/usr/bin/env python3
"""Conservative source-tree scan. Does not inspect any private runtime or credential store."""
import re,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
blocked_dirs={'competitions','shared','arena_work','exports','private','downloads','outbox','logs','__pycache__','.venv','.kaggle','smoke','models'}
blocked_names={'kaggle.json','access_token','settings.json','deployment.json','hardware_profile.json','python-selected','.env','.git-credentials'}
blocked_ext={'.csv','.tsv','.parquet','.zip','.joblib','.pkl','.pt','.pth','.safetensors','.bin','.pem','.key','.log','.ipynb','.pdf','.docx'}
patterns={
    'personal absolute home path':r'(?<![A-Za-z])/(?:home|Users)/[A-Za-z0-9_.-]+(?:/|\b)',
    'email address':r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
    'GitHub token':r'\bgh[pousr]_[A-Za-z0-9]{20,}\b',
    'API key':r'\bsk-[A-Za-z0-9_-]{25,}\b',
    'AWS key':r'\bAKIA[A-Z0-9]{16}\b',
    'private key':r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
    'Google OAuth token':r'\bya29\.[A-Za-z0-9_-]{20,}\b',
    'Slack token':r'\bxox[baprs]-[0-9A-Za-z-]{20,}\b',
    'literal secret assignment':r'(?im)^\s*(?:api_key|password|access_token|client_secret|kaggle_key)\s*[:=]\s*["\']?[A-Za-z0-9_-]{24,}["\']?\s*$',
}
errors=[]; n=0
for p in R.rglob('*'):
    rel=p.relative_to(R)
    if '.git' in rel.parts: continue
    if '__pycache__' in rel.parts or p.suffix=='.pyc': continue # generated locally, excluded from release ZIP
    if p.is_symlink(): errors.append(f'{rel}: symlink'); continue
    if p.is_dir(): continue
    if set(rel.parts)&blocked_dirs or p.name in blocked_names or p.suffix.lower() in blocked_ext: errors.append(f'{rel}: runtime/private artifact'); continue
    n+=1
    if p==Path(__file__): continue
    try: text=p.read_text()
    except UnicodeDecodeError: errors.append(f'{rel}: unreviewed binary'); continue
    for label,pattern in patterns.items():
        if re.search(pattern,text): errors.append(f'{rel}: {label}')
if errors:
    print('\n'.join(errors)); sys.exit('FAIL public-source audit')
print(f'PASS public-source pattern scan ({n} source/documentation files; no Git history in scope)')
