import base64
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

content = Path('badminton-shot-prediction/README.md').read_bytes()
payload = json.dumps({'content': base64.b64encode(content).decode('ascii'), 'encoding': 'base64'}).encode()
headers = {'Authorization': 'Basic ' + os.environ['QUALIA_GITHUB_BASIC'], 'Accept': 'application/vnd.github+json', 'User-Agent': 'Qualia', 'Content-Type': 'application/json'}
request = Request('https://api.github.com/repos/Lushenwar/badminton-shot-prediction/git/blobs', data=payload, headers=headers, method='POST')
try:
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
        print('Blob write accepted:', bool(result.get('sha')), 'HTTP', response.status)
except HTTPError as error:
    result = json.load(error)
    print('Blob write rejected: HTTP', error.code, 'message:', result.get('message'))
    print('Required permissions:', error.headers.get('X-Accepted-GitHub-Permissions'))
