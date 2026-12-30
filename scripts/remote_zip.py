"""List or extract single files from a large remote zip without downloading all of it."""
import argparse
import io
import pathlib
import zipfile

import requests

URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"


def resolve(source):
    return source if source.startswith("https://") else URL.format(id=source)


class RemoteFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP range requests."""

    def __init__(self, url, block=1 << 20):
        self.s, self.url, self.pos, self.block = requests.Session(), url, 0, block
        self.cache_start, self.cache = 0, b""
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60, stream=True)
        r.raise_for_status()
        if r.status_code != 206:
            hint = "download quota exceeded, try again tomorrow" if "Quota exceeded" in r.text[:500] else "no range support"
            raise RuntimeError(f"cannot read the archive: {hint}")
        self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        end = self.cache_start + len(self.cache)
        if not (self.cache_start <= self.pos and self.pos + n <= end):
            stop = min(self.pos + max(n, self.block), self.size) - 1
            r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{stop}"}, timeout=300)
            r.raise_for_status()
            if r.status_code != 206:
                raise RuntimeError("the server stopped serving this file (possibly a download quota)")
            self.cache_start, self.cache = self.pos, r.content
        i = self.pos - self.cache_start
        self.pos += n
        return self.cache[i : i + n]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="Google Drive file id or a direct https URL")
    p.add_argument("--extract", nargs="*", default=[], help="member names to save")
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/raw"))
    a = p.parse_args()
    with zipfile.ZipFile(RemoteFile(resolve(a.source), 8 << 20)) as z:
        if not a.extract:
            for i in z.infolist():
                print(f"{i.file_size}\t{i.filename}")
        for name in a.extract:
            # keep only the base name so an archive path can never escape --out
            dst = a.out / pathlib.PurePosixPath(name.replace("\\", "/")).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(dst, "wb") as f:
                while chunk := src.read(8 << 20):
                    f.write(chunk)
            print("saved", dst)


if __name__ == "__main__":
    main()
