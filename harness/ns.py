"""Private Linux namespaces for processes that run candidate code (standard library only).

`enter_private_namespaces()` moves the rest of a process into a fresh user, PID, IPC and network
namespace, as that PID namespace's init (pid 1). Inside it:

- no process outside can be named, so none can be signalled, `prlimit`ed or pidfd-opened;
- System V IPC objects, POSIX message queues and abstract UNIX sockets are private, so two
  workers cannot pass state to each other through them (inherited socketpairs still work);
- the network has only a down loopback;
- when init exits or is killed, the kernel kills and reaps every process left in the namespace.

`install_worker_guard()` adds a seccomp filter (stacked on the sandbox's own) that refuses with
EPERM what Landlock does not cover: new sockets of any family (a pathname UNIX socket would reach
host services, and so would a new datagram socketpair; the inherited socketpair keeps working),
io_uring, anonymous memory files and IPC objects (memfd_create, memfd_secret, System V shared
memory, message queues and semaphores, POSIX message queues: memory that RLIMIT_AS does not count), new processes (fork, vfork, clone without CLONE_THREAD; threads still work), every ioctl but a few terminal and fd-flag queries (others could set inode flags), changes to file metadata (chmod,
chown, utimes, xattrs, truncate by path) and leaving the process group (setsid, setpgid).
`limit_address_space()` caps each worker's memory (RLIMIT_AS). `limit_file_size()` caps every file the process writes (RLIMIT_FSIZE, hard limit included, which
only CAP_SYS_RESOURCE in the host user namespace could raise again).

`write_launcher(dir)` writes an executable that does the same and then execs the real Python. The
legacy screen points `sys.executable` at it, so every worker that the frozen legacy modules
(`grade.py`, `ipc.py`) start runs in its own namespaces, without changing those modules.

This module imports nothing outside the standard library, so a launcher costs one small Python
start-up before the worker's own."""

from __future__ import annotations

import os
import signal
import stat
import sys
from pathlib import Path

NAMESPACE_FLAGS = os.CLONE_NEWUSER | os.CLONE_NEWPID | os.CLONE_NEWIPC | os.CLONE_NEWNET


def enter_private_namespaces(holder_closes: tuple = (), holder_work=None) -> None:
    """Unshare and fork. The child returns as pid 1 of the new namespaces; the caller stays
    outside as a holder that closes `holder_closes`, runs `holder_work()` if given, waits for the
    child and exits with its status. A SIGKILL of the holder kills the child
    (PR_SET_PDEATHSIG), and so the namespace."""
    uid, gid = os.geteuid(), os.getegid()
    os.unshare(NAMESPACE_FLAGS)
    # Map this uid and gid to themselves, one to one. A nested launcher (a legacy worker inside the
    # screen supervisor) may create its own user namespace only if its ids are mapped here. The
    # mapping gives no right outside: the kernel still checks files against the same host ids.
    _write("/proc/self/setgroups", "deny")
    _write("/proc/self/uid_map", f"{uid} {uid} 1")
    _write("/proc/self/gid_map", f"{gid} {gid} 1")
    pid = os.fork()
    if pid == 0:
        # As init, the kernel drops every signal from inside the namespace that has no handler.
        # Python installs one for SIGINT (KeyboardInterrupt); remove it so that no descendant can
        # interrupt this process. SIGKILL from outside (the evaluator's cleanup) still works.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        try:
            import ctypes

            ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGKILL), 0, 0, 0)  # PR_SET_PDEATHSIG
        except Exception:
            pass
        return
    for obj in holder_closes:
        try:
            obj.close()
        except OSError:
            pass
    if holder_work is not None:
        try:
            holder_work()
        except BaseException:
            pass
    while True:
        try:
            _, status = os.waitpid(pid, 0)
            break
        except InterruptedError:
            continue
    code = os.waitstatus_to_exitcode(status)
    os._exit(code if code >= 0 else 128 - code)


def _write(path: str, text: str) -> None:
    fd = os.open(path, os.O_WRONLY)
    try:
        os.write(fd, text.encode())
    finally:
        os.close(fd)


MAX_FILE_BYTES = 16 << 20  # per file written by a worker (its stderr file included)
MAX_ADDRESS_BYTES = 3 << 29  # 1.5 GiB address space per worker (one process: it cannot fork) and supervisor
OUTPUT_HEAD_BYTES = 64 << 10  # launcher: bytes of each output stream passed on from the start
OUTPUT_TAIL_BYTES = 64 << 10  # ... and from the end (the last lines carry the error)

# setpgid setsid socket socketpair io_uring_setup/enter/register chmod fchmod fchmodat fchmodat2
# chown fchown lchown fchownat utime utimes futimesat utimensat setxattr lsetxattr fsetxattr
# removexattr lremovexattr fremovexattr truncate; then the ioctl number
# memfd_create memfd_secret, System V shmget shmat msgget msgsnd semget and POSIX mq_open (kernel
# memory that RLIMIT_AS does not count); fork vfork (x86_64 only); then the ioctl, clone and clone3
# numbers
_GUARD_SYSCALLS = {
    "x86_64": (0xC000003E, (109, 112, 41, 53, 425, 426, 427, 90, 91, 268, 452, 92, 93, 94, 260, 132, 235,
                            261, 280, 188, 189, 190, 197, 198, 199, 76, 319, 447, 29, 30, 68, 69, 64, 240,
                            57, 58), 16, 56, 435),
    "aarch64": (0xC00000B7, (154, 157, 198, 199, 425, 426, 427, 52, 53, 452, 55, 54, 88, 5, 6, 7, 14, 15, 16,
                             45, 279, 447, 194, 196, 186, 189, 190, 180), 29, 220, 435),
}
_CLONE_THREAD = 0x00010000
# The only ioctl commands a worker may issue (the same numbers on both architectures): terminal
# queries and close-on-exec / non-blocking flags, which Python itself uses. Every other command
# (inode flags, fs-verity, extent migration, ...) fails with ENOTTY, "not supported here".
_ALLOWED_IOCTLS = (0x5401, 0x5413, 0x540F, 0x541B, 0x5421, 0x5450, 0x5451)  # TCGETS TIOCGWINSZ
# TIOCGPGRP FIONREAD FIONBIO FIONCLEX FIOCLEX


def install_worker_guard() -> None:
    """Stack a seccomp filter refusing (EPERM) the calls listed in the module docstring. It
    survives exec and fork, and sets no_new_privs, which it needs."""
    import ctypes
    import errno
    import platform

    arch = platform.machine()
    if arch not in _GUARD_SYSCALLS:
        raise RuntimeError(f"worker guard unsupported on {arch!r}")
    audit, nrs, ioctl_nr, clone_nr, clone3_nr = _GUARD_SYSCALLS[arch]

    class _F(ctypes.Structure):
        _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint)]

    class _P(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_F))]

    eperm = 0x00050000 | errno.EPERM
    ops = [(0x20, 0, 0, 4), (0x15, 1, 0, audit), (0x06, 0, 0, 0x80000000),  # wrong arch: kill
           (0x20, 0, 0, 0), (0x54, 0, 0, 0x3FFFFFFF)]  # nr, x32 bit cleared
    for nr in nrs:
        ops += [(0x15, 0, 1, nr), (0x06, 0, 0, eperm)]
    # No new processes: clone3 says ENOSYS (glibc then falls back to clone, whose flags a filter
    # can read), and clone is allowed only for a thread (CLONE_THREAD). So a worker stays one
    # process, and its address-space cap bounds all of its memory.
    ops += [(0x15, 0, 1, clone3_nr), (0x06, 0, 0, 0x00050000 | errno.ENOSYS)]
    ops += [(0x15, 0, 4, clone_nr),  # not clone: skip the block (A still holds the number)
            (0x20, 0, 0, 16),  # low 32 bits of args[0], the flags
            (0x45, 1, 0, _CLONE_THREAD),  # JSET: a thread -> allow
            (0x06, 0, 0, eperm),
            (0x06, 0, 0, 0x7FFF0000)]
    n = len(_ALLOWED_IOCTLS)
    ops.append((0x15, 0, n + 3, ioctl_nr))  # not ioctl: skip to the final allow
    ops.append((0x20, 0, 0, 24))  # low 32 bits of args[1], the command (the kernel takes an int)
    for i, cmd in enumerate(_ALLOWED_IOCTLS):
        ops.append((0x15, n - i, 0, cmd))  # allowed: jump to the block's allow
    ops.append((0x06, 0, 0, 0x00050000 | errno.ENOTTY))
    ops.append((0x06, 0, 0, 0x7FFF0000))
    ops.append((0x06, 0, 0, 0x7FFF0000))
    arr = (_F * len(ops))(*(_F(*x) for x in ops))
    prog = _P(len(ops), arr)
    libc = ctypes.CDLL(None, use_errno=True)
    if int(libc.prctl(38, 1, 0, 0, 0)) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
    if int(libc.prctl(22, 2, ctypes.byref(prog), 0, 0)) != 0:  # PR_SET_SECCOMP, FILTER
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_SECCOMP) failed")


def limit_file_size(limit: int = MAX_FILE_BYTES) -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))


def limit_address_space(limit: int = MAX_ADDRESS_BYTES) -> None:
    """Cap the process's address space (soft = hard), so an allocation past it fails with
    MemoryError in that process instead of pressing on the evaluator's memory."""
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _pump_bounded(pairs: list[tuple[int, int]]) -> None:
    """Copy each (read fd, write fd) pair until EOF, passing on the first OUTPUT_HEAD_BYTES and
    the last OUTPUT_TAIL_BYTES and dropping the rest, so the reader's memory stays bounded."""
    import selectors

    sel = selectors.DefaultSelector()
    state = {}
    for r, w in pairs:
        sel.register(r, selectors.EVENT_READ)
        state[r] = {"w": w, "sent": 0, "head_full": False, "tail": bytearray(), "dropped": 0, "carry": b""}
    while state:
        for key, _ in sel.select():
            r = key.fd
            st = state[r]
            data = os.read(r, 65536)
            eof = not data
            if eof:
                data, st["carry"] = st["carry"], b""
            elif not st["head_full"]:
                data = st["carry"] + data  # never cut the head inside a character split by a read
                keep = _complete_prefix(data)
                data, st["carry"] = data[:keep], data[keep:]
            _consume(st, data)
            if st["head_full"] and st["carry"]:  # held-back bytes follow the data, into the tail
                carry, st["carry"] = st["carry"], b""
                _consume(st, carry)
            if eof:
                sel.unregister(r)
                if st["dropped"]:
                    _write_all(st["w"], f"\n[namespace launcher: {st['dropped']} bytes dropped]\n".encode())
                _write_all(st["w"], bytes(st["tail"]))
                os.close(r)
                del state[r]


def _consume(st: dict, data: bytes) -> None:
    """Pass `data` on while the head has room, keep the rest as the bounded tail."""
    if not st["head_full"] and data:
        room = OUTPUT_HEAD_BYTES - st["sent"]
        if len(data) > room:
            # end the head on a UTF-8 character boundary: never split a character
            while room > 0 and (data[room] & 0xC0) == 0x80:
                room -= 1
            st["head_full"] = True
        else:
            room = len(data)
        _write_all(st["w"], data[:room])
        st["sent"] += room
        data = data[room:]
    if data:
        st["tail"] += data
        extra = len(st["tail"]) - OUTPUT_TAIL_BYTES
        if extra > 0:
            while extra < len(st["tail"]) and (st["tail"][extra] & 0xC0) == 0x80:
                extra += 1  # start the tail on a character boundary too
            del st["tail"][:extra]
            st["dropped"] += extra


def _complete_prefix(b: bytes) -> int:
    """Length of b without a trailing, incomplete UTF-8 sequence (at most 3 bytes held back)."""
    for back in range(1, min(4, len(b)) + 1):
        c = b[-back]
        if (c & 0xC0) != 0x80:  # a lead or ASCII byte: is its sequence complete?
            need = 1 if c < 0x80 else 2 if c >> 5 == 0b110 else 3 if c >> 4 == 0b1110 else 4 if c >> 3 == 0b11110 else 1
            return len(b) - back if need > back else len(b)
    return len(b)


def _write_all(fd: int, data: bytes) -> None:
    try:
        while data:
            data = data[os.write(fd, data):]
    except OSError:
        pass


def launcher_main(python: str, args: list[str]) -> None:
    """The launcher's body: private namespaces, the worker guard and file-size cap, bounded
    stdout/stderr, then `python args...` as the namespaces' init."""
    pipes = [os.pipe(), os.pipe()]  # child's stdout, stderr
    keep = [os.dup(1), os.dup(2)]

    def pump() -> None:
        for _, w in pipes:
            os.close(w)
        _pump_bounded([(pipes[0][0], keep[0]), (pipes[1][0], keep[1])])

    enter_private_namespaces(holder_work=pump)
    try:
        for i, (r, w) in enumerate(pipes):
            os.dup2(w, i + 1)
            os.close(r)
            os.close(w)
        for fd in keep:
            os.close(fd)
        limit_file_size()
        limit_address_space()
        install_worker_guard()
        os.execv(python, [python, *args])
    except BaseException as exc:
        try:
            sys.stderr.write(f"namespace launcher: cannot start {python}: {exc}\n")
            sys.stderr.flush()
        finally:
            os._exit(127)


# Set by the screen supervisor while sys.executable points at a launcher: the interpreter itself,
# for the v2 worker, which enters its own namespaces and must fork once to do so.
REAL_EXECUTABLE: str | None = None


def python_executable() -> str:
    return REAL_EXECUTABLE or sys.executable


def write_launcher(directory: Path, python: str | None = None) -> Path:
    """Write an executable `python` in `directory` that runs `python` (default: this interpreter)
    in private namespaces, with the arguments it is given. Returns its path."""
    python = python or sys.executable
    root = str(Path(__file__).resolve().parent.parent)
    path = Path(directory) / "python"
    path.write_text(f"#!{python}\nimport sys\nsys.path.insert(0, {root!r})\n"
                    f"from harness.ns import launcher_main\nlauncher_main({python!r}, sys.argv[1:])\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path
