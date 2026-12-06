import ctypes
import errno
import os
import resource
import sys

source = sys.stdin.read()
for module in ("math", "typing", "collections", "itertools", "functools", "re",
               "heapq", "bisect", "operator", "string", "statistics", "fractions", "decimal", "random"):
    __import__(module)

lib = ctypes.CDLL("libseccomp.so.2")
lib.seccomp_init.argtypes = [ctypes.c_uint32]
lib.seccomp_init.restype = ctypes.c_void_p
lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
lib.seccomp_load.argtypes = [ctypes.c_void_p]
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
os.environ.clear()
os.chroot(sys.argv[1])
os.chdir("/")
os.setgroups([])
os.setgid(65534)
os.setuid(65534)
ctx = lib.seccomp_init(0x00050000 | errno.EPERM)
assert ctx
for name in ("write", "writev", "exit", "exit_group", "brk", "mmap", "munmap",
             "mremap", "mprotect", "madvise", "futex", "clock_gettime", "getrandom",
             "rt_sigaction", "rt_sigprocmask", "rt_sigreturn", "sigaltstack", "getpid"):
    nr = lib.seccomp_syscall_resolve_name(name.encode())
    assert nr >= 0 and lib.seccomp_rule_add(ctx, 0x7fff0000, nr, 0) == 0, name
assert lib.seccomp_load(ctx) == 0
exec(compile(source, "<candidate>", "exec"), {"__name__": "__main__"})
