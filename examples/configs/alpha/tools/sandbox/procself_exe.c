/*
 * /proc/<자기 pid>/... 를 /proc/self/... 로 바꿔 주는 preload 라이브러리.
 *
 * 이 세션의 Apptainer 는 PID namespace 안에 바깥 /proc 을 붙인다 (bindproc — docs/E2E_SANDBOX.md §6, 새 procfs 마운트를 커널이 거부한다).
 * 그 /proc 에는 namespace 안 pid 의 항목이 없다. Lean 4 는 getpid() 로 만든 "/proc/<pid>/exe" 를 readlink 해서 자기 위치를 찾으므로
 * `lean` 이 "failed to locate application" 으로, `lake env` 가 "could not detect the configuration of the Lake installation" 으로 끝난다.
 * /proc/self 는 바깥 procfs 에서도 읽는 프로세스 자신을 가리킨다 — 경로만 바꿔 준다. 보안 장치가 아니다 (네트워크 차단은 libblock_network.so).
 *
 * Build: gcc -shared -fPIC -O2 -o libprocself.so procself_exe.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

static const char *fix(const char *path, char *buf, size_t n) {
    char mine[32];
    int len;
    const char *rest;
    if (!path || strncmp(path, "/proc/", 6) != 0) return path;
    len = snprintf(mine, sizeof mine, "%d", (int)getpid());
    rest = path + 6;
    if (strncmp(rest, mine, (size_t)len) != 0 || (rest[len] != '/' && rest[len] != '\0')) return path;
    if (snprintf(buf, n, "/proc/self%s", rest + len) >= (int)n) return path;
    return buf;
}

ssize_t readlink(const char *path, char *out, size_t size) {
    static ssize_t (*real)(const char *, char *, size_t);
    char buf[4096];
    if (!real) real = dlsym(RTLD_NEXT, "readlink");
    return real(fix(path, buf, sizeof buf), out, size);
}

ssize_t __readlink_chk(const char *path, char *out, size_t size, size_t outlen) {
    (void)outlen;
    return readlink(path, out, size);
}
