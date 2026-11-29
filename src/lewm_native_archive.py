"""Read published HDF5 from compressed archives with bounded local disk use."""

import argparse
from functools import lru_cache
import hashlib
import io
from pathlib import Path
import tarfile
import tempfile

import h5py
import hdf5plugin  # Register codecs used in source archives.
import zstandard as zstd

from prepare_lewm_official_eval import DATA_NAMES, native_view


ARCHIVE_SHA256 = {
    "pusht":"7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318",
    "reacher":"4ff2385e49712caa89f21b8e0a246e2614b621d3f22cf2d1224d845e879a1cc2",
}
BLOCK = 8 * 1024**2


class BlockArchive(io.RawIOBase):
    """Seekable stream indexed by independently compressed temporary blocks."""

    def __init__(self, source, temporary, compression_level=1):
        self.file = temporary
        self.blocks = [0]
        self.position = self.size = 0
        codec = zstd.ZstdCompressor(level=compression_level)
        while payload := self.read_block(source):
            self.size += len(payload)
            self.file.write(codec.compress(payload))
            self.blocks.append(self.file.tell())
            if (len(self.blocks)-1) % 1024 == 0:
                print(f"Indexed {self.size/1024**3:.0f} GiB of original HDF5",flush=True)
        self.codec = zstd.ZstdDecompressor()
        self.block = lru_cache(maxsize=5)(self.load_block)

    @staticmethod
    def read_block(source):
        data = source.read(BLOCK)
        if not data or len(data)==BLOCK:
            return data
        chunks = [data]
        length = len(data)
        while length < BLOCK:
            more = source.read(BLOCK-length)
            if not more:
                break
            chunks.append(more)
            length += len(more)
        return b"".join(chunks)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET:0, io.SEEK_CUR:self.position, io.SEEK_END:self.size}[whence]
        if base+offset < 0:
            raise ValueError("Negative HDF5 file position")
        self.position = base+offset
        return self.position

    def load_block(self, index):
        lo,hi = self.blocks[index:index+2]
        self.file.seek(lo)
        return self.codec.decompress(self.file.read(hi-lo))

    def readinto(self, data):
        data = memoryview(data).cast("B")
        length = max(0,min(len(data),self.size-self.position))
        written = 0
        while written < length:
            index,start = divmod(self.position,BLOCK)
            take = min(length-written,BLOCK-start)
            data[written:written+take] = self.block(index)[start:start+take]
            written += take
            self.position += take
        return written


def materialize(task, output, source, source_name, seed, count, offset):
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryFile(dir=output) as temporary:
        stream = BlockArchive(source,temporary,compression_level=3 if task=="reacher" else 1)
        try:
            with h5py.File(stream,"r",driver="fileobj") as hdf:
                native_view(task,output,seed,count,offset,hdf,source_name)
        finally:
            stream.block.cache_clear()
            stream.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=DATA_NAMES,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--count",type=int,default=50)
    p.add_argument("--offset",type=int,default=25)
    a = p.parse_args()
    with a.archive.open("rb") as source:
        sha = hashlib.file_digest(source,"sha256").hexdigest()
        if sha!=ARCHIVE_SHA256[a.task]:
            raise ValueError(f"Unexpected published archive hash {sha}")
        source.seek(0)
        print(f"Verified {a.task} archive {sha}",flush=True)
        with zstd.ZstdDecompressor().stream_reader(source,read_across_frames=True) as expanded:
            if a.task == "pusht":
                materialize(a.task,a.output,expanded,f"pusht_expert_train.h5 from {sha}",a.seed,a.count,a.offset)
            else:
                with tarfile.open(fileobj=expanded,mode="r|") as tar:
                    for member in tar:
                        if member.isfile() and Path(member.name).name in ("reacher.h5","reacher_random.h5"):
                            print(f"Reading {member.name} ({member.size} bytes)",flush=True)
                            with tar.extractfile(member) as hdf:
                                materialize(a.task,a.output,hdf,f"{member.name} from {sha}",a.seed,a.count,a.offset)
                            return
                raise ValueError("Reacher HDF5 member absent in author archive")


if __name__ == "__main__":
    main()
