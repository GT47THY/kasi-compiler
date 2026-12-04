/* KASI runtime implementation.
   Memory comes from a bump allocator; small programs do not free it.
   The I/O layer is platform-specific but the rest is shared. */
#if defined(KASI_USE_PTHREADS) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "kasi_runtime.h"

#if defined(KASI_USE_PTHREADS) && !defined(_WIN32) && !defined(KASI_FREESTANDING) && !defined(__wasm__)
#include <pthread.h>
#include <unistd.h>
#endif

void __main(void) {}

/* The pip Zig wheel has no CRT, so a Windows DLL needs its own entry point. */
#if defined(_WIN32) && defined(KASI_BUILD_SHARED)
int DllMainCRTStartup(void *instance, unsigned long reason, void *reserved) {
    (void)instance; (void)reason; (void)reserved;
    return 1;
}
#endif

static bool k_equal(KValue a, KValue b);

#if defined(_WIN32)

typedef void *KHandle;
extern KHandle GetStdHandle(unsigned long);
extern int WriteFile(KHandle, const void *, unsigned long, unsigned long *, void *);
extern void ExitProcess(unsigned int);

#define KASI_STDOUT ((unsigned long)-11)
#define KASI_STDERR ((unsigned long)-12)

static void k_write_fd(unsigned long fd, const char *data, int64_t len) {
    unsigned long written = 0;
    /* Callers use POSIX-style 1/2; Win32 expects these pseudo-handles. */
    unsigned long handle_id = fd == 1 ? KASI_STDOUT : (fd == 2 ? KASI_STDERR : fd);
    if (len > 0) {
        WriteFile(GetStdHandle(handle_id), data, (unsigned long)len, &written, (void *)0);
    }
}

static void k_platform_abort(int code) { ExitProcess((unsigned int)code); }

#elif defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))

/* Direct syscalls: no libc, no CRT, works with `zig build-exe`. */
#if defined(__x86_64__)
#define KASI_SYS_WRITE 1
#define KASI_SYS_EXIT 60
static long k_syscall3(long number, long a, long b, long c) {
    register long r10 __asm__("r10") = c;
    register long rax __asm__("rax") = number;
    __asm__ volatile("syscall"
                     : "+a"(rax)
                     : "D"(a), "S"(b), "d"(c), "r"(r10)
                     : "rcx", "r11", "memory");
    return rax;
}
#else
#define KASI_SYS_WRITE 64
#define KASI_SYS_EXIT 93
static long k_syscall3(long number, long a, long b, long c) {
    register long x8 __asm__("x8") = number;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    __asm__ volatile("svc #0"
                     : "+r"(x0)
                     : "r"(x8), "r"(x1), "r"(x2)
                     : "memory");
    return x0;
}
#endif

static void k_write_fd(long fd, const char *data, int64_t len) {
    if (len > 0) k_syscall3(KASI_SYS_WRITE, fd, (long)data, len);
}

static void k_platform_abort(int code) {
    k_syscall3(KASI_SYS_EXIT, code, 0, 0);
    for (;;) {}
}

#elif (defined(__wasm__) && !defined(__wasi__)) || defined(__thumb__) || defined(KASI_FREESTANDING)

/* Freestanding WASM / microcontroller targets: deterministic, no host I/O. */
static void k_write_fd(int fd, const char *data, int64_t len) {
    (void)fd; (void)data; (void)len;
}

static void k_platform_abort(int code) { (void)code; __builtin_trap(); }

#else

/* macOS, WASI and other POSIX targets: use libc and link with -lc. */
extern long write(int, const void *, unsigned long);
extern void _exit(int);

static void k_write_fd(int fd, const char *data, int64_t len) {
    if (len > 0) write(fd, data, (unsigned long)len);
}

static void k_platform_abort(int code) { _exit(code); }

#endif

/* Buffer stdout so a program with several prints performs one host write at
   exit instead of one syscall per line. This matters on Windows, where each
   WriteFile call costs more than the entire short benchmark's compute. */
#define KASI_OUT_CAP 4096
static char k_out_buffer[KASI_OUT_CAP];
static int64_t k_out_len = 0;

static void k_out_flush(void) {
    if (k_out_len > 0) {
        k_write_fd(1, k_out_buffer, k_out_len);
        k_out_len = 0;
    }
}

static void k_abort(int code) {
    k_out_flush();
    k_platform_abort(code);
}

void k_write(const char *data, int64_t len) {
    while (len > 0) {
        int64_t room = KASI_OUT_CAP - k_out_len;
        int64_t i;
        if (len < room) room = len;
        for (i = 0; i < room; ++i) k_out_buffer[k_out_len + i] = data[i];
        k_out_len += room;
        data += room;
        len -= room;
        if (k_out_len == KASI_OUT_CAP) k_out_flush();
    }
}

void k_exit(int code) {
    k_out_flush();
    k_platform_abort(code);
}

/* ------------------------------------------------------------ multicore
   Only the runtime owns threads. Generated work functions are pure integer
   reductions over disjoint ranges, so no locks, allocator access, exception
   state or output buffer is touched from a worker. Targets without native
   threads run the same work function once on the calling thread. */

#define KASI_PARALLEL_MAX_THREADS 16
#define KASI_PARALLEL_MIN_WORK 4096

typedef struct {
    KParallelI64Fn fn;
    int64_t begin;
    int64_t end;
    int64_t result;
} KParallelArg;

#if defined(KASI_USE_PTHREADS) && !defined(_WIN32) && !defined(KASI_FREESTANDING) && !defined(__wasm__)

static void *k_parallel_worker(void *raw) {
    KParallelArg *arg = (KParallelArg *)raw;
    arg->result = arg->fn(arg->begin, arg->end);
    return (void *)0;
}

int64_t k_parallel_for_i64(int64_t begin, int64_t end, KParallelI64Fn fn) {
    int64_t total = end - begin;
    KParallelArg args[KASI_PARALLEL_MAX_THREADS];
    pthread_t threads[KASI_PARALLEL_MAX_THREADS];
    int started = 0;
    int count = 1;
    int i;
    int64_t sum = 0;
    if (!fn || total <= 0) return 0;
    if (total >= KASI_PARALLEL_MIN_WORK) {
        long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        if (cpus > 1) count = (int)cpus;
    }
    if (count > KASI_PARALLEL_MAX_THREADS) count = KASI_PARALLEL_MAX_THREADS;
    for (i = 0; i < count; ++i) {
        args[i].fn = fn;
        args[i].begin = begin + (total * i) / count;
        args[i].end = begin + (total * (i + 1)) / count;
        args[i].result = 0;
        if (i == 0) {
            args[i].result = fn(args[i].begin, args[i].end);
        } else if (
            pthread_create(&threads[started], (const pthread_attr_t *)0,
                           k_parallel_worker, &args[i]) == 0
        ) {
            ++started;
        } else {
            args[i].result = fn(args[i].begin, args[i].end);
        }
    }
    for (i = 0; i < started; ++i) pthread_join(threads[i], (void **)0);
    for (i = 0; i < count; ++i) sum += args[i].result;
    return sum;
}

#elif defined(_WIN32) && !defined(KASI_FREESTANDING)

#if defined(__i386__) || defined(_M_IX86)
#define KASI_WINAPI __stdcall
#else
#define KASI_WINAPI
#endif

typedef unsigned long (KASI_WINAPI *KThreadProc)(void *);
extern void *KASI_WINAPI CreateThread(void *, size_t, KThreadProc, void *, unsigned long, unsigned long *);
extern unsigned long KASI_WINAPI WaitForSingleObject(void *, unsigned long);
extern int KASI_WINAPI CloseHandle(void *);

typedef struct {
    union {
        uint32_t dwOemId;
        struct {
            uint16_t wProcessorArchitecture;
            uint16_t wReserved;
        } parts;
    } u;
    uint32_t dwPageSize;
    void *lpMinimumApplicationAddress;
    void *lpMaximumApplicationAddress;
    uintptr_t dwActiveProcessorMask;
    uint32_t dwNumberOfProcessors;
    uint32_t dwProcessorType;
    uint32_t dwAllocationGranularity;
    uint16_t wProcessorLevel;
    uint16_t wProcessorRevision;
} KSystemInfo;
extern void KASI_WINAPI GetSystemInfo(KSystemInfo *);

typedef struct {
    KParallelArg args[KASI_PARALLEL_MAX_THREADS];
    void *handles[KASI_PARALLEL_MAX_THREADS];
} KParallelJob;

static unsigned long KASI_WINAPI k_parallel_worker(void *raw) {
    KParallelArg *arg = (KParallelArg *)raw;
    arg->result = arg->fn(arg->begin, arg->end);
    return 0;
}

int64_t k_parallel_for_i64(int64_t begin, int64_t end, KParallelI64Fn fn) {
    int64_t total = end - begin;
    KSystemInfo info;
    KParallelJob job;
    int count = 1;
    int i;
    int64_t sum = 0;
    if (!fn || total <= 0) return 0;
    GetSystemInfo(&info);
    if (total >= KASI_PARALLEL_MIN_WORK && info.dwNumberOfProcessors > 1) {
        count = (int)info.dwNumberOfProcessors;
    }
    if (count > KASI_PARALLEL_MAX_THREADS) count = KASI_PARALLEL_MAX_THREADS;
    for (i = 0; i < count; ++i) {
        job.args[i].fn = fn;
        job.args[i].begin = begin + (total * i) / count;
        job.args[i].end = begin + (total * (i + 1)) / count;
        job.args[i].result = 0;
        job.handles[i] = (void *)0;
    }
    for (i = 1; i < count; ++i) {
        job.handles[i] = CreateThread(
            (void *)0, 0, k_parallel_worker, &job.args[i], 0, (unsigned long *)0
        );
        if (!job.handles[i]) {
            job.args[i].result = fn(job.args[i].begin, job.args[i].end);
        }
    }
    job.args[0].result = fn(job.args[0].begin, job.args[0].end);
    for (i = 1; i < count; ++i) {
        if (job.handles[i]) {
            WaitForSingleObject(job.handles[i], 0xFFFFFFFFUL);
            CloseHandle(job.handles[i]);
        }
    }
    for (i = 0; i < count; ++i) sum += job.args[i].result;
    return sum;
}

#else

int64_t k_parallel_for_i64(int64_t begin, int64_t end, KParallelI64Fn fn) {
    if (!fn || end <= begin) return 0;
    return fn(begin, end);
}

#endif

/* ------------------------------------------- exception state / unwinding
   A portable alternative to setjmp/longjmp: raising only sets a flag, and
   generated C checks it after statements. This works on libc-free Linux,
   Windows, WASI and freestanding targets alike. */

KException k_exception = { "Exception", "", { K_NONE, { 0 } } };
bool k_exc_active = false;

void k_raise(const char *type, const char *message) {
    k_exception.type = type ? type : "Exception";
    k_exception.message = message ? message : "";
    k_exception.value = k_none();
    k_exc_active = true;
}

void k_raise_value(const char *type, KValue value) {
    k_exception.type = type ? type : "Exception";
    k_exception.message = "";
    k_exception.value = value;
    k_exc_active = true;
}

void k_fail(const char *message) { k_raise("RuntimeError", message); }

void k_clear_exception(void) {
    k_exc_active = false;
    k_exception.type = "Exception";
    k_exception.message = "";
    k_exception.value = k_none();
}

void k_restore_exception(KException exception) {
    k_exception = exception;
    k_exc_active = true;
}

bool k_exc_matches(const char *type) {
    if (!k_exc_active) return false;
    if (!type) return true; /* bare except */
    if (k_str_eq(k_str_new(type), k_str_new(k_exception.type))) return true;
    return k_is_subclass(k_exception.type, type);
}

KValue k_exc_value(void) {
    if (k_exc_active && k_exception.value.tag != K_NONE) return k_exception.value;
    return k_from_str(k_str_new(k_exception.message ? k_exception.message : ""));
}

KValue k_exc_type_value(void) {
    return k_from_str(k_str_new(k_exception.type ? k_exception.type : "Exception"));
}

void k_check_uncaught(void) {
    if (!k_exc_active) return;
    k_write_fd(2, "KASI uncaught ", 14);
    for (const char *p = k_exception.type; *p; ++p) k_write_fd(2, p, 1);
    const char *message = k_exception.message;
    if ((!message || !message[0]) && k_exception.value.tag == K_STR && k_exception.value.as.s) {
        message = k_exception.value.as.s->data;
    }
    if (message && message[0]) {
        k_write_fd(2, ": ", 2);
        for (const char *p = message; *p; ++p) k_write_fd(2, p, 1);
    }
    k_write_fd(2, "\n", 1);
    k_abort(1);
}

void k_runtime_error(const char *message) { k_raise("RuntimeError", message); }

/* --------------------------------------------- profile event (PGO / --train) */

static void k_write_int_fd(int fd, int64_t value) {
    char buffer[24];
    char digits[24];
    int count = 0;
    bool negative = value < 0;
    uint64_t magnitude = negative
        ? (uint64_t)(-(value + 1)) + 1u
        : (uint64_t)value;
    if (magnitude == 0u) {
        digits[count++] = '0';
    } else {
        while (magnitude != 0u) {
            digits[count++] = (char)('0' + (int)(magnitude % 10u));
            magnitude /= 10u;
        }
    }
    int n = 0;
    if (negative) buffer[n++] = '-';
    for (int i = count - 1; i >= 0; --i) buffer[n++] = digits[i];
    k_write_fd(fd, buffer, n);
}

static const char *k_type_name(KValue value) {
    switch (value.tag) {
        case K_INT: return "int";
        case K_FLOAT: return "float";
        case K_BOOL: return "bool";
        case K_STR: return "str";
        case K_LIST: return "list";
        case K_DICT: return "dict";
        case K_OBJ: return "object";
        case K_MODULE: return "module";
        case K_FUNC: return "function";
        case K_GEN: return "generator";
        default: return "none";
    }
}

void k_profile_event(const char *function, int index, KValue value) {
    k_write_fd(2, "KASI_TYPE:", 10);
    for (const char *p = function; *p; ++p) k_write_fd(2, p, 1);
    k_write_fd(2, ":", 1);
    k_write_int_fd(2, index);
    k_write_fd(2, ":", 1);
    const char *name = k_type_name(value);
    for (const char *p = name; *p; ++p) k_write_fd(2, p, 1);
    k_write_fd(2, "\n", 1);
}

/* ------------------------------------------------ memory + byte helpers */

#ifndef KASI_ARENA_BYTES
#define KASI_ARENA_BYTES (32u * 1024u * 1024u)
#endif
static unsigned char k_arena[KASI_ARENA_BYTES];
static size_t k_arena_used = 0;

static void *k_alloc(size_t size) {
    size = (size + 15u) & ~(size_t)15u;
    if (size == 0 || k_arena_used + size > KASI_ARENA_BYTES) {
        k_write_fd(2, "KASI out of memory\n", 18);
    k_abort(1);
    }
    void *result = &k_arena[k_arena_used];
    k_arena_used += size;
    return result;
}

static size_t k_strlen(const char *text) {
    size_t n = 0;
    while (text[n] != '\0') ++n;
    return n;
}

static void k_memcpy(char *dst, const char *src, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = src[i];
}

static int k_memcmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    return 0;
}

/* -------------------------------------------------------------- numbers */

static KStr *k_str_bytes(const char *bytes, size_t len) {
    KStr *result = (KStr *)k_alloc(sizeof(KStr));
    result->len = (int64_t)len;
    result->data = (char *)k_alloc(len + 1);
    k_memcpy(result->data, bytes, len);
    result->data[len] = '\0';
    return result;
}

static KStr *k_i64_str(int64_t value) {
    char buffer[32];
    int n = 0;
    bool negative = value < 0;
    uint64_t magnitude = negative ? (uint64_t)(-(value + 1)) + 1u : (uint64_t)value;
    char digits[32];
    int count = 0;
    if (magnitude == 0u) {
        digits[count++] = '0';
    } else {
        while (magnitude != 0u) {
            digits[count++] = (char)('0' + (int)(magnitude % 10u));
            magnitude /= 10u;
        }
    }
    if (negative) buffer[n++] = '-';
    for (int i = count - 1; i >= 0; --i) buffer[n++] = digits[i];
    return k_str_bytes(buffer, (size_t)n);
}

static KStr *k_f64_str(double value) {
    if (value != value) return k_str_new("nan");
    char buffer[128];
    int n = 0;
    if (value < 0.0) {
        buffer[n++] = '-';
        value = -value;
    }
    KStr *whole = k_i64_str((int64_t)value);
    for (int64_t i = 0; i < whole->len; ++i) buffer[n++] = whole->data[i];
    buffer[n++] = '.';
    double fraction = value - (double)(int64_t)value;
    for (int digit = 0; digit < 6; ++digit) {
        fraction *= 10.0;
        int d = (int)fraction;
        buffer[n++] = (char)('0' + d);
        fraction -= (double)d;
    }
    while (n > 0 && buffer[n - 1] == '0') --n;
    if (n > 0 && buffer[n - 1] == '.') --n;
    return k_str_bytes(buffer, (size_t)n);
}

double k_div_f64(double x, double y) {
    if (y == 0.0) { k_raise("ZeroDivisionError", "division by zero"); return 0.0; }
    return x / y;
}

double k_floor_f64(double x) {
    double truncated = (double)(int64_t)x;
    if (x < 0.0 && truncated > x) truncated -= 1.0;
    return truncated;
}

double k_floor_div_f64(double x, double y) {
    if (y == 0.0) { k_raise("ZeroDivisionError", "floor division by zero"); return 0.0; }
    return k_floor_f64(x / y);
}

double k_fmod_f64(double x, double y) {
    if (y == 0.0) { k_raise("ZeroDivisionError", "modulo by zero"); return 0.0; }
    return x - k_floor_f64(x / y) * y;
}

double k_pow_f64(double a, double b) {
    if (b == (double)(int64_t)b) {
        int64_t exponent = (int64_t)b;
        if (exponent < 0) return 0.0;
        double result = 1.0;
        for (int64_t i = 0; i < exponent; ++i) result *= a;
        return result;
    }
    return a; /* non-integer exponents are not supported by the tiny runtime */
}

static bool k_is_num(KValue v) {
    return v.tag == K_INT || v.tag == K_FLOAT || v.tag == K_BOOL;
}

static double k_number(KValue v) {
    switch (v.tag) {
        case K_INT: return (double)v.as.i;
        case K_FLOAT: return v.as.f;
        case K_BOOL: return v.as.b ? 1.0 : 0.0;
        default: k_fail("expected a number"); return 0.0;
    }
}

/* Boxing/unboxing helpers are static inline in kasi_runtime.h so generated
   programs can inline them without LTO. */

int64_t k_str_to_int(KStr *s) {
    size_t i = 0;
    bool negative = false;
    if (s->len > 0 && s->data[0] == '-') { negative = true; i = 1; }
    int64_t result = 0;
    for (; i < (size_t)s->len; ++i) {
        char c = s->data[i];
        if (c < '0' || c > '9') { k_raise("ValueError", "invalid integer literal"); return 0; }
        result = result * 10 + (c - '0');
    }
    return negative ? -result : result;
}

double k_str_to_double(KStr *s) {
    size_t i = 0;
    bool negative = false;
    if (s->len > 0 && s->data[0] == '-') { negative = true; i = 1; }
    double result = 0.0;
    for (; i < (size_t)s->len && s->data[i] >= '0' && s->data[i] <= '9'; ++i) {
        result = result * 10.0 + (double)(s->data[i] - '0');
    }
    if (i < (size_t)s->len && s->data[i] == '.') {
        ++i;
        double scale = 0.1;
        for (; i < (size_t)s->len && s->data[i] >= '0' && s->data[i] <= '9'; ++i) {
            result += (double)(s->data[i] - '0') * scale;
            scale *= 0.1;
        }
    }
    if (i != (size_t)s->len) { k_raise("ValueError", "invalid float literal"); return 0.0; }
    return negative ? -result : result;
}

/* -------------------------------------------------------------- strings */

KStr *k_str_new(const char *text) { return k_str_bytes(text, k_strlen(text)); }

KStr *k_str_concat(KStr *a, KStr *b) {
    size_t la = (size_t)a->len, lb = (size_t)b->len;
    KStr *result = (KStr *)k_alloc(sizeof(KStr));
    result->len = (int64_t)(la + lb);
    result->data = (char *)k_alloc(la + lb + 1);
    k_memcpy(result->data, a->data, la);
    k_memcpy(result->data + la, b->data, lb);
    result->data[la + lb] = '\0';
    return result;
}

KStr *k_str_char(KStr *s, int64_t index) {
    if (index < 0) index += s->len;
    if (index < 0 || index >= s->len) {
        k_raise("IndexError", "string index out of range");
        return k_str_new("");
    }
    return k_str_bytes(s->data + index, 1);
}

bool k_str_eq(KStr *a, KStr *b) {
    return a->len == b->len && k_memcmp(a->data, b->data, (size_t)a->len) == 0;
}

int k_str_cmp(KStr *a, KStr *b) {
    size_t n = (size_t)(a->len < b->len ? a->len : b->len);
    int result = n == 0 ? 0 : k_memcmp(a->data, b->data, n);
    if (result != 0) return result < 0 ? -1 : 1;
    if (a->len == b->len) return 0;
    return a->len < b->len ? -1 : 1;
}

KStr *k_to_str(KValue v) {
    switch (v.tag) {
        case K_STR: return v.as.s;
        case K_INT: return k_i64_str(v.as.i);
        case K_FLOAT: return k_f64_str(v.as.f);
        case K_BOOL: return k_str_new(v.as.b ? "True" : "False");
        case K_NONE: return k_str_new("None");
        case K_LIST: {
            KStr *result = k_str_new("[");
            KList *list = v.as.l;
            for (int64_t i = 0; i < list->len; ++i) {
                if (i > 0) result = k_str_concat(result, k_str_new(", "));
                result = k_str_concat(result, k_to_str(list->items[i]));
            }
            return k_str_concat(result, k_str_new("]"));
        }
        case K_DICT: {
            KStr *result = k_str_new("{");
            KDict *dict = v.as.d;
            bool first = true;
            for (int64_t i = 0; i < dict->cap; ++i) {
                if (!dict->entries[i].used) continue;
                if (!first) result = k_str_concat(result, k_str_new(", "));
                first = false;
                result = k_str_concat(result, k_to_str(dict->entries[i].key));
                result = k_str_concat(result, k_str_new(": "));
                result = k_str_concat(result, k_to_str(dict->entries[i].value));
            }
            return k_str_concat(result, k_str_new("}"));
        }
        case K_OBJ: {
            KStr *result = k_str_new("<");
            result = k_str_concat(result, v.as.o->class_name);
            return k_str_concat(result, k_str_new(" object>"));
        }
        case K_MODULE: {
            KStr *result = k_str_new("<module '");
            result = k_str_concat(result, v.as.module);
            return k_str_concat(result, k_str_new("'>"));
        }
        case K_FUNC: {
            KStr *result = k_str_new("<function ");
            result = k_str_concat(result, v.as.func->name);
            return k_str_concat(result, k_str_new(">"));
        }
        case K_GEN: return k_str_new("<generator>");
    }
    return k_str_new("");
}

/* --------------------------------------------------------------- lists */

KList *k_list_new(void) {
    KList *list = (KList *)k_alloc(sizeof(KList));
    list->items = (KValue *)0;
    list->len = 0;
    list->cap = 0;
    return list;
}

void k_list_append(KList *list, KValue value) {
    if (list->len == list->cap) {
        int64_t cap = list->cap == 0 ? 8 : list->cap * 2;
        KValue *items = (KValue *)k_alloc((size_t)cap * sizeof(KValue));
        for (int64_t i = 0; i < list->len; ++i) items[i] = list->items[i];
        list->items = items;
        list->cap = cap;
    }
    list->items[list->len++] = value;
}

void k_list_extend(KList *target, KList *source) {
    for (int64_t i = 0; i < source->len; ++i) k_list_append(target, source->items[i]);
}

KList *k_list_from(int n, ...) {
    KList *list = k_list_new();
    __builtin_va_list args;
    __builtin_va_start(args, n);
    for (int i = 0; i < n; ++i) k_list_append(list, __builtin_va_arg(args, KValue));
    __builtin_va_end(args);
    return list;
}

static int64_t k_index(KList *list, int64_t index) {
    if (index < 0) index += list->len;
    if (index < 0 || index >= list->len) {
        k_raise("IndexError", "list index out of range");
        return 0;
    }
    return index;
}

KValue k_list_get(KList *list, int64_t index) {
    return list->items[k_index(list, index)];
}

void k_list_set(KList *list, int64_t index, KValue value) {
    list->items[k_index(list, index)] = value;
}

KList *k_list_concat(KList *a, KList *b) {
    KList *result = k_list_new();
    for (int64_t i = 0; i < a->len; ++i) k_list_append(result, a->items[i]);
    for (int64_t i = 0; i < b->len; ++i) k_list_append(result, b->items[i]);
    return result;
}

KList *k_range(int n, ...) {
    int64_t start = 0, stop = 0, step = 1;
    __builtin_va_list args;
    __builtin_va_start(args, n);
    if (n == 1) {
        stop = __builtin_va_arg(args, int64_t);
    } else if (n >= 2) {
        start = __builtin_va_arg(args, int64_t);
        stop = __builtin_va_arg(args, int64_t);
        if (n >= 3) step = __builtin_va_arg(args, int64_t);
    }
    __builtin_va_end(args);
    if (step == 0) { k_raise("ValueError", "range() step cannot be zero"); return k_list_new(); }
    KList *result = k_list_new();
    for (int64_t value = start;
         step > 0 ? value < stop : value > stop;
         value += step) {
        k_list_append(result, k_from_int64(value));
    }
    return result;
}

int64_t k_len_dyn(KValue v) {
    if (v.tag == K_STR) return v.as.s->len;
    if (v.tag == K_LIST) return v.as.l->len;
    if (v.tag == K_DICT) return v.as.d->len;
    if (v.tag == K_OBJ) return v.as.o->fields->len;
    k_fail("object has no len()");
    return 0;
}

/* --------------------------------------------------------------- hashing */

static uint64_t k_hash(KValue v) {
    uint64_t hash = 1469598103934665603ull;
    switch (v.tag) {
        case K_INT:
        case K_BOOL: {
            uint64_t bits = (uint64_t)(v.tag == K_BOOL ? (v.as.b ? 1 : 0) : v.as.i);
            bits ^= bits >> 33;
            bits *= 0xff51afd7ed558ccdull;
            return bits;
        }
        case K_FLOAT: {
            uint64_t bits = 0;
            k_memcpy((char *)&bits, (const char *)&v.as.f, sizeof(bits));
            return bits ^ (bits >> 29);
        }
        case K_STR:
        case K_MODULE: {
            KStr *s = v.tag == K_STR ? v.as.s : v.as.module;
            for (int64_t i = 0; i < s->len; ++i) {
                hash ^= (unsigned char)s->data[i];
                hash *= 1099511628211ull;
            }
            return hash;
        }
        case K_LIST:
            return (uint64_t)(size_t)v.as.l;
        case K_DICT:
            return (uint64_t)(size_t)v.as.d;
        case K_OBJ:
            return (uint64_t)(size_t)v.as.o;
        case K_FUNC:
            return (uint64_t)(size_t)v.as.func;
        case K_GEN:
            return (uint64_t)(size_t)v.as.gen;
        case K_NONE:
            return 0;
    }
    return hash;
}

/* ----------------------------------------------------------- dictionaries */

static KEntry *k_dict_find(KDict *dict, KValue key) {
    if (dict == (KDict *)0 || dict->cap == 0) return (KEntry *)0;
    uint64_t mask = (uint64_t)dict->cap - 1u;
    uint64_t index = k_hash(key) & mask;
    KEntry *deleted = (KEntry *)0;
    for (;;) {
        KEntry *entry = &dict->entries[index];
        if (!entry->used && !entry->deleted) return deleted;
        if (entry->used && k_equal(entry->key, key)) return entry;
        if (entry->deleted && deleted == (KEntry *)0) deleted = entry;
        index = (index + 1u) & mask;
    }
}

static void k_dict_insert_raw(KDict *dict, KValue key, KValue value) {
    uint64_t mask = (uint64_t)dict->cap - 1u;
    uint64_t index = k_hash(key) & mask;
    for (;;) {
        KEntry *entry = &dict->entries[index];
        if (!entry->used && !entry->deleted) {
            entry->used = true;
            entry->key = key;
            entry->value = value;
            ++dict->len;
            return;
        }
        index = (index + 1u) & mask;
    }
}

static void k_dict_resize(KDict *dict, int64_t cap) {
    KEntry *old = dict->entries;
    int64_t old_cap = dict->cap;
    dict->entries = (KEntry *)k_alloc((size_t)cap * sizeof(KEntry));
    for (int64_t i = 0; i < cap; ++i) {
        dict->entries[i].used = false;
        dict->entries[i].deleted = false;
        dict->entries[i].key = k_none();
        dict->entries[i].value = k_none();
    }
    dict->cap = cap;
    dict->len = 0;
    for (int64_t i = 0; i < old_cap; ++i) {
        if (old[i].used) k_dict_insert_raw(dict, old[i].key, old[i].value);
    }
}

KDict *k_dict_new(void) {
    KDict *dict = (KDict *)k_alloc(sizeof(KDict));
    dict->entries = (KEntry *)0;
    dict->len = 0;
    dict->cap = 0;
    return dict;
}

KDict *k_dict_from(int n, ...) {
    KDict *dict = k_dict_new();
    __builtin_va_list args;
    __builtin_va_start(args, n);
    for (int i = 0; i < n; ++i) {
        KValue key = __builtin_va_arg(args, KValue);
        KValue value = __builtin_va_arg(args, KValue);
        k_dict_set(dict, key, value);
    }
    __builtin_va_end(args);
    return dict;
}

KValue k_dict_get(KDict *dict, KValue key) {
    KEntry *entry = k_dict_find(dict, key);
    return entry != (KEntry *)0 && entry->used ? entry->value : k_none();
}

KValue k_dict_get_default(KDict *dict, KValue key, KValue fallback) {
    KEntry *entry = k_dict_find(dict, key);
    return entry != (KEntry *)0 && entry->used ? entry->value : fallback;
}

void k_dict_set(KDict *dict, KValue key, KValue value) {
    KEntry *entry = k_dict_find(dict, key);
    if (entry != (KEntry *)0 && entry->used) {
        entry->value = value;
        return;
    }
    if (dict->cap == 0 || (dict->len + 1) * 10 >= dict->cap * 7) {
        int64_t cap = dict->cap == 0 ? 8 : dict->cap * 2;
        k_dict_resize(dict, cap);
        entry = (KEntry *)0;
    }
    if (entry != (KEntry *)0 && entry->deleted) {
        entry->used = true;
        entry->deleted = false;
        entry->key = key;
        entry->value = value;
        ++dict->len;
        return;
    }
    k_dict_insert_raw(dict, key, value);
}

bool k_dict_contains(KDict *dict, KValue key) {
    KEntry *entry = k_dict_find(dict, key);
    return entry != (KEntry *)0 && entry->used;
}

bool k_dict_delete(KDict *dict, KValue key) {
    KEntry *entry = k_dict_find(dict, key);
    if (entry == (KEntry *)0 || !entry->used) return false;
    entry->used = false;
    entry->deleted = true;
    --dict->len;
    return true;
}

int64_t k_dict_len(KDict *dict) { return dict->len; }

KList *k_dict_keys(KDict *dict) {
    KList *result = k_list_new();
    for (int64_t i = 0; i < dict->cap; ++i) {
        if (dict->entries[i].used) k_list_append(result, dict->entries[i].key);
    }
    return result;
}

KList *k_dict_values(KDict *dict) {
    KList *result = k_list_new();
    for (int64_t i = 0; i < dict->cap; ++i) {
        if (dict->entries[i].used) k_list_append(result, dict->entries[i].value);
    }
    return result;
}

KDict *k_dict_copy(KDict *dict) {
    KDict *result = k_dict_new();
    k_dict_update(result, dict);
    return result;
}

void k_dict_update(KDict *target, KDict *source) {
    for (int64_t i = 0; i < source->cap; ++i) {
        if (source->entries[i].used) {
            k_dict_set(target, source->entries[i].key, source->entries[i].value);
        }
    }
}

/* ---------------------------------------------------- class hierarchy */

typedef struct {
    KStr *name;
    KList *bases;
} KClassEntry;

static KClassEntry *k_classes = (KClassEntry *)0;
static int64_t k_classes_len = 0;
static int64_t k_classes_cap = 0;

static int64_t k_class_index(const char *name) {
    if (!name) return -1;
    KStr *wanted = k_str_new(name);
    for (int64_t i = 0; i < k_classes_len; ++i) {
        if (k_str_eq(k_classes[i].name, wanted)) return i;
    }
    return -1;
}

void k_register_class(const char *name, int base_count, ...) {
    if (!name) return;
    KList *bases = k_list_new();
    __builtin_va_list args;
    __builtin_va_start(args, base_count);
    for (int i = 0; i < base_count; ++i) {
        const char *base = __builtin_va_arg(args, const char *);
        if (base) k_list_append(bases, k_from_str(k_str_new(base)));
    }
    __builtin_va_end(args);
    int64_t index = k_class_index(name);
    if (index >= 0) {
        k_classes[index].bases = bases;
        return;
    }
    if (k_classes_len == k_classes_cap) {
        int64_t cap = k_classes_cap == 0 ? 8 : k_classes_cap * 2;
        KClassEntry *entries = (KClassEntry *)k_alloc((size_t)cap * sizeof(KClassEntry));
        for (int64_t i = 0; i < k_classes_len; ++i) entries[i] = k_classes[i];
        k_classes = entries;
        k_classes_cap = cap;
    }
    k_classes[k_classes_len].name = k_str_new(name);
    k_classes[k_classes_len].bases = bases;
    ++k_classes_len;
}

static void k_mro_append(KList *mro, KDict *seen, KStr *name) {
    if (!name || k_dict_contains(seen, k_from_str(name))) return;
    k_dict_set(seen, k_from_str(name), k_none());
    k_list_append(mro, k_from_str(name));
    int64_t index = k_class_index(name->data);
    if (index < 0) return;
    KList *bases = k_classes[index].bases;
    for (int64_t i = 0; i < bases->len; ++i) {
        k_mro_append(mro, seen, bases->items[i].as.s);
    }
}

KList *k_class_mro(const char *name) {
    KList *mro = k_list_new();
    if (!name) return mro;
    k_mro_append(mro, k_dict_new(), k_str_new(name));
    return mro;
}

bool k_is_subclass(const char *name, const char *base) {
    if (!name || !base) return false;
    KStr *wanted = k_str_new(base);
    KList *mro = k_class_mro(name);
    for (int64_t i = 0; i < mro->len; ++i) {
        if (k_str_eq(mro->items[i].as.s, wanted)) return true;
    }
    return false;
}

bool k_is_instance(KValue value, const char *name) {
    if (value.tag != K_OBJ || !name) return false;
    return k_is_subclass(value.as.o->class_name->data, name);
}

/* ------------------------------------------------ objects and methods */

typedef struct {
    KStr *class_name;
    KStr *method_name;
    KMethodEx method;
} KMethodEntry;

static KMethodEntry *k_methods = (KMethodEntry *)0;
static int64_t k_methods_len = 0;
static int64_t k_methods_cap = 0;

KValue k_object_new(const char *class_name) {
    KObject *object = (KObject *)k_alloc(sizeof(KObject));
    object->class_name = k_str_new(class_name);
    object->fields = k_dict_new();
    object->is_super = false;
    object->super_self = k_none();
    KValue value;
    value.tag = K_OBJ;
    value.as.o = object;
    return value;
}

KValue k_super(KValue object, const char *class_name) {
    if (object.tag != K_OBJ || !class_name) {
        k_raise("RuntimeError", "super() requires an object and a class");
        return k_none();
    }
    /* A zero-argument super() names the class that defines the current
       method. Resolution must continue after that class in the MRO or the
       call would recurse into the method we are already executing. */
    const char *target = class_name;
    KList *mro = k_class_mro(object.as.o->class_name->data);
    for (int64_t i = 0; i + 1 < mro->len; ++i) {
        if (k_str_eq(mro->items[i].as.s, k_str_new(class_name))) {
            target = mro->items[i + 1].as.s->data;
            break;
        }
    }
    KValue value = k_object_new(target);
    value.as.o->fields = object.as.o->fields;
    value.as.o->is_super = true;
    value.as.o->super_self = object;
    return value;
}

KValue k_object_get_attr(KValue object, const char *name) {
    if (object.tag == K_OBJ) {
        return k_dict_get(object.as.o->fields, k_from_str(k_str_new(name)));
    }
    k_fail("attribute lookup requires an object");
    return k_none();
}

void k_object_set_attr(KValue object, const char *name, KValue value) {
    if (object.tag != K_OBJ) { k_raise("AttributeError", "attribute assignment requires an object"); return; }
    k_dict_set(object.as.o->fields, k_from_str(k_str_new(name)), value);
}

KValue k_attr(KValue value, const char *name) {
    if (value.tag == K_OBJ) return k_object_get_attr(value, name);
    if (value.tag == K_MODULE) return k_module_attr(value, name);
    if (value.tag == K_FUNC && name && k_str_eq(k_str_new(name), k_str_new("__name__"))) {
        return k_from_str(value.as.func->name);
    }
    if (value.tag == K_DICT) return k_dict_get(value.as.d, k_from_str(k_str_new(name)));
    return k_none();
}

KStr *k_object_class_name(KValue object) {
    if (object.tag == K_OBJ) return object.as.o->class_name;
    k_fail("expected an object");
    return k_str_new("");
}

void k_register_method(const char *class_name, const char *method_name, KMethodEx method) {
    for (int64_t i = 0; i < k_methods_len; ++i) {
        if (k_str_eq(k_methods[i].class_name, k_str_new(class_name)) &&
            k_str_eq(k_methods[i].method_name, k_str_new(method_name))) {
            k_methods[i].method = method;
            return;
        }
    }
    if (k_methods_len == k_methods_cap) {
        int64_t cap = k_methods_cap == 0 ? 8 : k_methods_cap * 2;
        KMethodEntry *entries = (KMethodEntry *)k_alloc((size_t)cap * sizeof(KMethodEntry));
        for (int64_t i = 0; i < k_methods_len; ++i) entries[i] = k_methods[i];
        k_methods = entries;
        k_methods_cap = cap;
    }
    k_methods[k_methods_len].class_name = k_str_new(class_name);
    k_methods[k_methods_len].method_name = k_str_new(method_name);
    k_methods[k_methods_len].method = method;
    ++k_methods_len;
}

KValue k_call_method_ex(KValue object, const char *name, int argc, KValue *argv, KDict *kwargs) {
    if (object.tag != K_OBJ) { k_raise("AttributeError", "method call requires an object"); return k_none(); }
    KStr *method_name = k_str_new(name);
    KList *mro = k_class_mro(object.as.o->class_name->data);
    for (int64_t i = 0; i < mro->len; ++i) {
        for (int64_t j = 0; j < k_methods_len; ++j) {
            if (k_str_eq(k_methods[j].class_name, mro->items[i].as.s) &&
                k_str_eq(k_methods[j].method_name, method_name)) {
                KValue receiver = object.as.o->is_super ? object.as.o->super_self : object;
                return k_methods[j].method(receiver, argc, argv, kwargs);
            }
        }
    }
    k_raise("AttributeError", "object has no such method");
    return k_none();
}

KValue k_call_method_list(KValue object, const char *name, KList *args, KDict *kwargs) {
    return k_call_method_ex(object, name, (int)args->len, args->items, kwargs);
}

KValue k_call_method(KValue object, const char *name, int argc, KValue *argv) {
    return k_call_method_ex(object, name, argc, argv, k_dict_new());
}

KValue k_call_method_v(KValue object, const char *name, int argc, ...) {
    KValue stack_args[16];
    KValue *argv = stack_args;
    if (argc < 0) { k_raise("RuntimeError", "invalid method argument count"); return k_none(); }
    if (argc > 16) argv = (KValue *)k_alloc((size_t)argc * sizeof(KValue));
    __builtin_va_list args;
    __builtin_va_start(args, argc);
    for (int i = 0; i < argc; ++i) argv[i] = __builtin_va_arg(args, KValue);
    __builtin_va_end(args);
    return k_call_method(object, name, argc, argv);
}

KValue k_function_new(KFuncEx fn, KValue closure, const char *name) {
    KFunction *function = (KFunction *)k_alloc(sizeof(KFunction));
    function->fn = fn;
    function->closure = closure;
    function->name = k_str_new(name ? name : "<function>");
    function->is_bound = false;
    function->object = k_none();
    function->method = k_str_new("");
    KValue value;
    value.tag = K_FUNC;
    value.as.func = function;
    return value;
}

KValue k_bound_method(KValue object, const char *name) {
    KFunction *function = (KFunction *)k_alloc(sizeof(KFunction));
    function->fn = (KFuncEx)0;
    function->closure = k_none();
    function->name = k_str_new(name ? name : "<method>");
    function->is_bound = true;
    function->object = object;
    function->method = k_str_new(name ? name : "");
    KValue value;
    value.tag = K_FUNC;
    value.as.func = function;
    return value;
}

KValue k_call_function_value(KValue fn, int argc, KValue *argv, KDict *kwargs) {
    if (fn.tag == K_FUNC) {
        KFunction *function = fn.as.func;
        if (function->is_bound) {
            return k_call_method_ex(function->object, function->method->data,
                                    argc, argv, kwargs);
        }
        if (!function->fn) {
            k_raise("TypeError", "function has no implementation");
            return k_none();
        }
        return function->fn(function->closure, argc, argv, kwargs);
    }
    if (fn.tag == K_OBJ) {
        if (!k_has_method(fn, "__call__")) {
            k_raise("TypeError", "object is not callable");
            return k_none();
        }
        return k_call_method_ex(fn, "__call__", argc, argv, kwargs);
    }
    k_raise("TypeError", "value is not callable");
    return k_none();
}

/* ---------------------------------------------- generators and iterators */

static KGenerator *k_generator_alloc(KGenFn fn, KDict *locals) {
    KGenerator *generator = (KGenerator *)k_alloc(sizeof(KGenerator));
    generator->fn = fn;
    generator->state = 0;
    generator->index = 0;
    generator->source = k_none();
    generator->value = k_none();
    generator->result = k_none();
    generator->locals = locals ? locals : k_dict_new();
    return generator;
}

KValue k_generator_new(KGenFn fn, KDict *locals) {
    return k_from_generator(k_generator_alloc(fn, locals));
}

static KValue k_list_iter_resume(KGenerator *generator) {
    if (generator->state < 0) return k_none();
    KList *list = generator->source.as.l;
    if (generator->index >= list->len) {
        generator->state = -1;
        return k_none();
    }
    return list->items[generator->index++];
}

static KValue k_str_iter_resume(KGenerator *generator) {
    if (generator->state < 0) return k_none();
    KStr *string = generator->source.as.s;
    if (generator->index >= string->len) {
        generator->state = -1;
        return k_none();
    }
    return k_from_str(k_str_char(string, generator->index++));
}

KValue k_iter(KValue value) {
    if (value.tag == K_GEN) return value;
    KGenFn fn = (KGenFn)0;
    if (value.tag == K_LIST || value.tag == K_DICT) {
        fn = k_list_iter_resume;
        if (value.tag == K_DICT) value = k_from_list(k_dict_keys(value.as.d));
    } else if (value.tag == K_STR) {
        fn = k_str_iter_resume;
    } else {
        k_raise("TypeError", "value is not iterable");
        return k_none();
    }
    KGenerator *generator = k_generator_alloc(fn, (KDict *)0);
    generator->source = value;
    return k_from_generator(generator);
}

static KValue k_resume(KValue iterator, KValue send, bool raise_on_done) {
    if (iterator.tag != K_GEN) {
        k_raise("TypeError", "next() requires an iterator");
        return k_none();
    }
    KGenerator *generator = iterator.as.gen;
    if (generator->state < 0) {
        if (raise_on_done) k_raise("StopIteration", "generator exhausted");
        return k_none();
    }
    generator->value = send;
    KValue result = generator->fn(generator);
    if (generator->state < 0 && raise_on_done) {
        k_raise("StopIteration", "generator exhausted");
        return k_none();
    }
    return result;
}

KValue k_iter_next(KValue iterator) {
    return k_resume(iterator, k_none(), true);
}

KValue k_iter_next_or_none(KValue iterator) {
    return k_resume(iterator, k_none(), false);
}

KValue k_generator_result(KValue generator) {
    if (generator.tag != K_GEN) {
        k_raise("TypeError", "expected a generator");
        return k_none();
    }
    return generator.as.gen->result;
}

KValue k_coroutine_run(KValue coroutine) {
    if (coroutine.tag != K_GEN) return coroutine;
    while (coroutine.as.gen->state >= 0 && !k_exc_active) {
        (void)k_iter_next_or_none(coroutine);
    }
    if (k_exc_active) return k_none();
    return coroutine.as.gen->result;
}

bool k_has_method(KValue object, const char *name) {
    if (object.tag != K_OBJ || !name) return false;
    KStr *method_name = k_str_new(name);
    KList *mro = k_class_mro(object.as.o->class_name->data);
    for (int64_t i = 0; i < mro->len; ++i) {
        for (int64_t j = 0; j < k_methods_len; ++j) {
            if (k_str_eq(k_methods[j].class_name, mro->items[i].as.s) &&
                k_str_eq(k_methods[j].method_name, method_name)) return true;
        }
    }
    return false;
}

KValue k_with_enter(KValue manager) {
    if (!k_has_method(manager, "__enter__")) {
        k_raise("AttributeError", "object has no __enter__ method");
        return k_none();
    }
    return k_call_method_v(manager, "__enter__", 0);
}

bool k_with_exit(KValue manager, KValue exc_type, KValue exc_value) {
    if (!k_has_method(manager, "__exit__")) {
        k_raise("AttributeError", "object has no __exit__ method");
        return false;
    }
    KException saved = k_exception;
    bool had_exception = k_exc_active;
    k_clear_exception();
    KValue result = k_call_method_v(manager, "__exit__", 3, exc_type, exc_value, k_none());
    bool raised = k_exc_active;
    bool suppress = !raised && k_truthy(result);
    if (!suppress && had_exception && !raised) k_restore_exception(saved);
    return suppress;
}

typedef struct {
    KStr *name;
    KDict *attrs;
} KModuleEntry;

static KModuleEntry *k_modules = (KModuleEntry *)0;
static int64_t k_modules_len = 0;
static int64_t k_modules_cap = 0;

static KModuleEntry *k_module_entry(const char *name) {
    KStr *wanted = k_str_new(name ? name : "");
    for (int64_t i = 0; i < k_modules_len; ++i) {
        if (k_str_eq(k_modules[i].name, wanted)) return &k_modules[i];
    }
    if (k_modules_len == k_modules_cap) {
        int64_t cap = k_modules_cap == 0 ? 8 : k_modules_cap * 2;
        KModuleEntry *grown = (KModuleEntry *)k_alloc((size_t)cap * sizeof(KModuleEntry));
        for (int64_t i = 0; i < k_modules_len; ++i) grown[i] = k_modules[i];
        k_modules = grown;
        k_modules_cap = cap;
    }
    KModuleEntry *entry = &k_modules[k_modules_len++];
    entry->name = wanted;
    entry->attrs = k_dict_new();
    return entry;
}

KValue k_module_new(const char *name) {
    KModuleEntry *entry = k_module_entry(name);
    KValue value;
    value.tag = K_MODULE;
    value.as.module = entry->name;
    return value;
}

KValue k_module_attr(KValue module, const char *name) {
    if (module.tag != K_MODULE || !name) return k_none();
    KModuleEntry *entry = k_module_entry(module.as.module->data);
    return k_dict_get(entry->attrs, k_from_str(k_str_new(name)));
}

void k_module_set_attr(KValue module, const char *name, KValue value) {
    if (module.tag != K_MODULE || !name) return;
    KModuleEntry *entry = k_module_entry(module.as.module->data);
    k_dict_set(entry->attrs, k_from_str(k_str_new(name)), value);
}

/* ----------------------------------------------------------- arithmetic */

int64_t k_floor_div_i64(int64_t a, int64_t b) {
    if (b == 0) { k_raise("ZeroDivisionError", "integer division by zero"); return 0; }
    return (int64_t)k_floor_f64((double)a / (double)b);
}

int64_t k_mod_i64(int64_t a, int64_t b) {
    if (b == 0) { k_raise("ZeroDivisionError", "integer modulo by zero"); return 0; }
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

int64_t k_pow_i64(int64_t a, int64_t b) {
    if (b < 0) { k_raise("ValueError", "negative exponent in integer power"); return 1; }
    int64_t result = 1;
    for (int64_t i = 0; i < b; ++i) result *= a;
    return result;
}

static KValue k_numeric_binary(KValue a, KValue b, int op) {
    if (!k_is_num(a) || !k_is_num(b)) { k_raise("TypeError", "unsupported operand types"); return k_none(); }
    bool floating = a.tag == K_FLOAT || b.tag == K_FLOAT;
    double x = k_number(a), y = k_number(b);
    switch (op) {
        case 0:
            return floating ? k_from_double(x + y)
                            : k_from_int64((int64_t)x + (int64_t)y);
        case 1:
            return floating ? k_from_double(x - y)
                            : k_from_int64((int64_t)x - (int64_t)y);
        case 2:
            return floating ? k_from_double(x * y)
                            : k_from_int64((int64_t)x * (int64_t)y);
        case 3:
            if (y == 0.0) { k_raise("ZeroDivisionError", "division by zero"); return k_none(); }
            return k_from_double(x / y);
        case 4:
            if (y == 0.0) { k_raise("ZeroDivisionError", "division by zero"); return k_none(); }
            return floating ? k_from_double(k_floor_f64(x / y))
                            : k_from_int64(k_floor_div_i64((int64_t)x, (int64_t)y));
        case 5:
            if (y == 0.0) { k_raise("ZeroDivisionError", "modulo by zero"); return k_none(); }
            return floating ? k_from_double(k_fmod_f64(x, y))
                            : k_from_int64(k_mod_i64((int64_t)x, (int64_t)y));
        case 6:
            return floating ? k_from_double(k_pow_f64(x, y))
                            : k_from_int64(k_pow_i64((int64_t)x, (int64_t)y));
    }
    return k_none();
}

KValue k_add(KValue a, KValue b) {
    if (a.tag == K_STR && b.tag == K_STR) return k_from_str(k_str_concat(a.as.s, b.as.s));
    if (a.tag == K_LIST && b.tag == K_LIST) return k_from_list(k_list_concat(a.as.l, b.as.l));
    return k_numeric_binary(a, b, 0);
}
KValue k_sub(KValue a, KValue b) { return k_numeric_binary(a, b, 1); }
KValue k_mul(KValue a, KValue b) { return k_numeric_binary(a, b, 2); }
KValue k_div(KValue a, KValue b) { return k_numeric_binary(a, b, 3); }
KValue k_floordiv(KValue a, KValue b) { return k_numeric_binary(a, b, 4); }
KValue k_mod(KValue a, KValue b) { return k_numeric_binary(a, b, 5); }
KValue k_pow(KValue a, KValue b) { return k_numeric_binary(a, b, 6); }

KValue k_neg(KValue a) {
    if (a.tag == K_INT) return k_from_int64(-a.as.i);
    if (a.tag == K_FLOAT) return k_from_double(-a.as.f);
    if (a.tag == K_BOOL) return k_from_int64(a.as.b ? -1 : 0);
    k_fail("unsupported operand type for unary -");
    return k_none();
}

KValue k_pos(KValue a) {
    if (k_is_num(a)) return a;
    k_fail("unsupported operand type for unary +");
    return k_none();
}

/* --------------------------------------------------------- comparisons */

static bool k_equal(KValue a, KValue b) {
    if (k_is_num(a) && k_is_num(b)) return k_number(a) == k_number(b);
    if (a.tag == K_STR && b.tag == K_STR) return k_str_eq(a.as.s, b.as.s);
    if (a.tag == K_LIST && b.tag == K_LIST) {
        KList *x = a.as.l, *y = b.as.l;
        if (x->len != y->len) return false;
        for (int64_t i = 0; i < x->len; ++i) {
            if (!k_equal(x->items[i], y->items[i])) return false;
        }
        return true;
    }
    if (a.tag == K_DICT && b.tag == K_DICT) {
        KDict *x = a.as.d, *y = b.as.d;
        if (x->len != y->len) return false;
        for (int64_t i = 0; i < x->cap; ++i) {
            if (!x->entries[i].used) continue;
            KValue value = k_dict_get(y, x->entries[i].key);
            if (value.tag == K_NONE && !k_dict_contains(y, x->entries[i].key)) return false;
            if (!k_equal(value, x->entries[i].value)) return false;
        }
        return true;
    }
    if (a.tag == K_OBJ && b.tag == K_OBJ) return a.as.o == b.as.o;
    if (a.tag == K_MODULE && b.tag == K_MODULE) return a.as.module == b.as.module;
    if (a.tag == K_FUNC && b.tag == K_FUNC) return a.as.func == b.as.func;
    return a.tag == b.tag && a.tag == K_NONE;
}

static int k_order(KValue a, KValue b) {
    if (k_is_num(a) && k_is_num(b)) {
        double x = k_number(a), y = k_number(b);
        return x < y ? -1 : (x > y ? 1 : 0);
    }
    if (a.tag == K_STR && b.tag == K_STR) return k_str_cmp(a.as.s, b.as.s);
    if (a.tag == K_LIST && b.tag == K_LIST) {
        KList *x = a.as.l, *y = b.as.l;
        int64_t n = x->len < y->len ? x->len : y->len;
        for (int64_t i = 0; i < n; ++i) {
            int c = k_order(x->items[i], y->items[i]);
            if (c != 0) return c;
        }
        return x->len < y->len ? -1 : (x->len > y->len ? 1 : 0);
    }
    k_fail("unsupported operands for ordering comparison");
    return 0;
}

KValue k_eq(KValue a, KValue b) { return k_from_bool(k_equal(a, b)); }
KValue k_ne(KValue a, KValue b) { return k_from_bool(!k_equal(a, b)); }
KValue k_lt(KValue a, KValue b) { return k_from_bool(k_order(a, b) < 0); }
KValue k_le(KValue a, KValue b) { return k_from_bool(k_order(a, b) <= 0); }
KValue k_gt(KValue a, KValue b) { return k_from_bool(k_order(a, b) > 0); }
KValue k_ge(KValue a, KValue b) { return k_from_bool(k_order(a, b) >= 0); }

bool k_contains(KValue container, KValue item) {
    if (container.tag == K_LIST) {
        KList *list = container.as.l;
        for (int64_t i = 0; i < list->len; ++i) {
            if (k_equal(list->items[i], item)) return true;
        }
        return false;
    }
    if (container.tag == K_DICT || container.tag == K_OBJ) {
        return k_dict_contains(k_as_dict(container), item);
    }
    if (container.tag == K_STR && item.tag == K_STR) {
        KStr *haystack = container.as.s;
        KStr *needle = item.as.s;
        if (needle->len == 0) return true;
        if (needle->len > haystack->len) return false;
        for (int64_t i = 0; i <= haystack->len - needle->len; ++i) {
            if (k_memcmp(haystack->data + i, needle->data, (size_t)needle->len) == 0) {
                return true;
            }
        }
        return false;
    }
    k_fail("argument is not a container");
    return false;
}

/* ------------------------------------------------------------ printing */

static void k_write_str(KStr *s) { k_write(s->data, s->len); }

void k_print_str(KStr *s) {
    k_write_str(s);
    k_write("\n", 1);
}
void k_print(KValue v) { k_print_str(k_to_str(v)); }
void k_print_int(int64_t v) { k_print_str(k_i64_str(v)); }
void k_print_double(double v) { k_print_str(k_f64_str(v)); }
void k_print_bool(bool v) { k_print_str(k_str_new(v ? "True" : "False")); }

void k_print_many(int n, ...) {
    __builtin_va_list args;
    __builtin_va_start(args, n);
    for (int i = 0; i < n; ++i) {
        if (i > 0) k_write(" ", 1);
        k_write_str(k_to_str(__builtin_va_arg(args, KValue)));
    }
    __builtin_va_end(args);
    k_write("\n", 1);
}
