"""zipget.py <url> <outdir> <prefix> [<prefix> ...]: extract only members whose names start with a prefix from a remote zip, using HTTP range requests."""
import sys, io, os, zipfile, urllib.request, shutil

class RangeFile(io.RawIOBase):
    def __init__(self, url, block=32 << 20):
        self.url, self.block, self.pos = url, block, 0
        r = urllib.request.urlopen(urllib.request.Request(url, method='HEAD')); self.size = int(r.headers['Content-Length'])
        self.buf_start, self.buf = 0, b''
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off; return self.pos
    def _fetch(self, start, n):
        end = min(self.size, start + n) - 1
        for k in range(5):
            try:
                req = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end}'})
                return urllib.request.urlopen(req, timeout=120).read()
            except Exception as e:
                if k == 4: raise
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b''
        if not (self.buf_start <= self.pos and self.pos + n <= self.buf_start + len(self.buf)):
            self.buf_start = self.pos; self.buf = self._fetch(self.pos, max(n, self.block))
        o = self.pos - self.buf_start; d = self.buf[o:o + n]; self.pos += len(d); return d
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

if __name__ == '__main__':
    url, out, *pre = sys.argv[1:]
    z = zipfile.ZipFile(RangeFile(url))
    mem = [m for m in z.infolist() if any(m.filename.startswith(p) for p in pre)]
    print(len(mem), 'members', sum(m.file_size for m in mem) / 1e9, 'GB', flush=True)
    for m in mem:
        dst = os.path.join(out, m.filename)
        if m.is_dir(): os.makedirs(dst, exist_ok=True); continue
        if os.path.exists(dst) and os.path.getsize(dst) == m.file_size: continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with z.open(m) as s, open(dst + '.part', 'wb') as d: shutil.copyfileobj(s, d, 8 << 20)
        os.replace(dst + '.part', dst)
    print('done', flush=True)
