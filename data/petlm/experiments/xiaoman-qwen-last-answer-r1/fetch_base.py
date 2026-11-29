import concurrent.futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'base'
MODEL.mkdir(exist_ok=True)
REPO = 'Qwen/Qwen3-4B-Instruct-2507'
REV = 'cdbee75f17c01a7cc42f958dc650907174af0554'


def download(entry):
    name, size = entry['path'], entry['size']
    path = MODEL / name
    partial = path.with_suffix(path.suffix+'.partial')

    def verify(p):
        if not p.is_file() or p.stat().st_size != size:
            return False
        if 'lfs' in entry:
            with p.open('rb') as stream:
                return hashlib.file_digest(stream, 'sha256').hexdigest() == entry['lfs']['oid']
        return hashlib.sha1(f'blob {size}\0'.encode()+p.read_bytes()).hexdigest() == entry['oid']

    if verify(path):
        return
    for attempt in range(5):
        try:
            n = partial.stat().st_size if partial.exists() else 0
            if n < size:
                headers = {'User-Agent':'PetLM-local-training'}
                if n:
                    headers['Range'] = f'bytes={n}-'
                url = f'https://huggingface.co/{REPO}/resolve/{REV}/{name}?download=true'
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=40) as response:
                    if n and response.status != 206:
                        n = 0
                    with partial.open('ab' if n else 'wb') as stream:
                        while block := response.read(2**20):
                            stream.write(block)
                            n += len(block)
                            if size>10**8 and n%(256*2**20)<2**20:
                                print(name, n, '/', size, flush=True)
            if not verify(partial):
                if partial.exists() and partial.stat().st_size >= size:
                    partial.unlink()
                raise IOError('Incomplete or incorrect hash')
            partial.replace(path)
            print('verified', name, flush=True)
            return
        except (OSError, IOError) as e:
            print(name, attempt+1, str(e).split('?')[0], flush=True)
            if attempt == 4:
                raise
            time.sleep(2)


if __name__ == '__main__':
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/tree/{REV}',timeout=20) as r:
        entries = [x for x in json.load(r) if x['type']=='file' and not x['path'].startswith('.')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, entries))
    (ROOT/'base-source.json').write_text(json.dumps(dict(repo=REPO,revision=REV,files=entries),indent=2)+'\n')
