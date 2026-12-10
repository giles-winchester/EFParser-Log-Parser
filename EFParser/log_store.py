"""Disk-backed store of log contents for one parse.

A parse needs every line's content twice: once to index it for demonstration
selection, then again to parse it, and demonstrations can be any line of the
input, earlier or later. Holding them all in a DataFrame costs about half a
gigabyte per million lines. Here the contents are written back to back, UTF-8,
to one file, and memory holds only where each line starts: 8 bytes a line.
A line is read back as a slice of the memory-mapped file.
"""

import mmap
import os
from array import array
from collections.abc import Iterator


class LogStore:
    """Append every line, call `finish()`, then read lines by index or in order."""

    def __init__(self, path: str):
        self.path = path
        self._file = open(path, "wb", buffering=1 << 20)
        # _offsets[i] is where line i starts; one more entry marks the end of the last line.
        self._offsets = array("Q", [0])
        self._mm: mmap.mmap | None = None
        self._data: bytes | mmap.mmap = b""

    def append(self, content: str) -> None:
        data = content.encode("utf-8")
        self._file.write(data)
        self._offsets.append(self._offsets[-1] + len(data))

    def finish(self) -> None:
        """Stop appending and map the file for reading."""
        self._file.close()
        # mmap refuses an empty file; an empty store reads from b"" instead.
        if self._offsets[-1] > 0:
            with open(self.path, "rb") as f:
                self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._data = self._mm

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def __getitem__(self, idx: int) -> str:
        return self._data[self._offsets[idx]:self._offsets[idx + 1]].decode("utf-8")

    def __iter__(self) -> Iterator[str]:
        for idx in range(len(self)):
            yield self[idx]

    def close(self) -> None:
        """Release the mapping and delete the file."""
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        self._data = b""
        if not self._file.closed:
            self._file.close()
        if os.path.exists(self.path):
            os.remove(self.path)
