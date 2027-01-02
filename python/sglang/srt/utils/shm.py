import mmap
import os
import sys
from multiprocessing import shared_memory


class _PosixAttachment:
    """A non-owning mapping for Python versions before SharedMemory(track=False)."""

    def __init__(self, name: str):
        self.name = name
        fd = shared_memory._posixshmem.shm_open("/" + name, os.O_RDWR, mode=0o600)
        try:
            self.size = os.fstat(fd).st_size
            self._mapping = mmap.mmap(fd, self.size)
        finally:
            os.close(fd)
        self.buf = memoryview(self._mapping)

    def close(self) -> None:
        self.buf.release()
        self._mapping.close()


def attach_shared_memory(name: str) -> shared_memory.SharedMemory | _PosixAttachment:
    """Attach without asking the reader's resource tracker to unlink the segment."""
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    if os.name != "posix":
        return shared_memory.SharedMemory(name=name)
    # Registering then unregistering would also forget the creator's ownership
    # when both processes share a resource tracker.
    return _PosixAttachment(name)
