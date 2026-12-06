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
static KStr *k_repr_str(KValue value);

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
                KValue item = list->items[i];
                result = k_str_concat(
                    result,
                    item.tag == K_STR ? k_repr_str(item) : k_to_str(item)
                );
            }
            return k_str_concat(result, k_str_new("]"));
        }
        case K_DICT: {
            KStr *result = k_str_new("{");
            KDict *dict = v.as.d;
            for (int64_t i = 0; i < dict->order->len; ++i) {
                if (i > 0) result = k_str_concat(result, k_str_new(", "));
                KValue key = dict->order->items[i];
                KValue item = k_dict_get(dict, key);
                result = k_str_concat(
                    result,
                    key.tag == K_STR ? k_repr_str(key) : k_to_str(key)
                );
                result = k_str_concat(result, k_str_new(": "));
                result = k_str_concat(
                    result,
                    item.tag == K_STR ? k_repr_str(item) : k_to_str(item)
                );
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
    dict->order = k_list_new();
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
        k_list_append(dict->order, key);
        return;
    }
    k_dict_insert_raw(dict, key, value);
    k_list_append(dict->order, key);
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
    for (int64_t i = 0; i < dict->order->len; ++i) {
        if (k_equal(dict->order->items[i], key)) {
            for (int64_t j = i; j + 1 < dict->order->len; ++j) {
                dict->order->items[j] = dict->order->items[j + 1];
            }
            --dict->order->len;
            break;
        }
    }
    return true;
}

int64_t k_dict_len(KDict *dict) { return dict->len; }

KList *k_dict_keys(KDict *dict) {
    KList *result = k_list_new();
    for (int64_t i = 0; i < dict->order->len; ++i) {
        k_list_append(result, dict->order->items[i]);
    }
    return result;
}

KList *k_dict_values(KDict *dict) {
    KList *result = k_list_new();
    for (int64_t i = 0; i < dict->order->len; ++i) {
        k_list_append(result, k_dict_get(dict, dict->order->items[i]));
    }
    return result;
}

KDict *k_dict_copy(KDict *dict) {
    KDict *result = k_dict_new();
    k_dict_update(result, dict);
    return result;
}

void k_dict_update(KDict *target, KDict *source) {
    for (int64_t i = 0; i < source->order->len; ++i) {
        KValue key = source->order->items[i];
        k_dict_set(target, key, k_dict_get(source, key));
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
    if (value.tag == K_LIST || value.tag == K_DICT || value.tag == K_STR) {
        return k_bound_method(value, name);
    }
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
    if (object.tag != K_OBJ) {
        if (object.tag == K_LIST || object.tag == K_DICT || object.tag == K_STR) {
            return k_builtin_method(object, name, argc, argv, kwargs);
        }
        k_raise("AttributeError", "method call requires an object");
        return k_none();
    }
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

/* ------------------------------------------------------------- globals */

static KDict *k_global_store = (KDict *)0;

void k_global_set(const char *name, KValue value) {
    if (!k_global_store) k_global_store = k_dict_new();
    k_dict_set(k_global_store, k_from_str(k_str_new(name ? name : "")), value);
}

KValue k_global_get(const char *name) {
    if (!k_global_store) return k_none();
    return k_dict_get(k_global_store, k_from_str(k_str_new(name ? name : "")));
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

/* ------------------------------------------------- built-in method helpers */

static bool k_cstr_eq(const char *a, const char *b) {
    if (!a || !b) return a == b;
    while (*a && *b) {
        if (*a != *b) return false;
        ++a;
        ++b;
    }
    return *a == *b;
}

static KValue k_arg_at(int argc, KValue *argv, int index, KValue fallback) {
    return index >= 0 && index < argc ? argv[index] : fallback;
}

static int64_t k_arg_i64(int argc, KValue *argv, int index, int64_t fallback) {
    return index >= 0 && index < argc ? k_as_int64(argv[index]) : fallback;
}

/* Convert any iterable into a fresh list of values. Lists are copied so
   callers can mutate the result without touching the source. */
KList *k_iterable_list(KValue value) {
    KList *result = k_list_new();
    if (value.tag == K_LIST) {
        for (int64_t i = 0; i < value.as.l->len; ++i) {
            k_list_append(result, value.as.l->items[i]);
        }
        return result;
    }
    if (value.tag == K_STR) {
        for (int64_t i = 0; i < value.as.s->len; ++i) {
            k_list_append(result, k_from_str(k_str_char(value.as.s, i)));
        }
        return result;
    }
    KValue iterator = k_iter(value);
    if (k_exc_active) return result;
    for (;;) {
        KValue item = k_iter_next_or_none(iterator);
        if (k_exc_active) break;
        if (item.tag == K_NONE) break;
        k_list_append(result, item);
    }
    return result;
}

/* ------------------------------------------------------------- slicing */

static void k_slice_bounds(
    int64_t len, int64_t *start, int64_t *stop, int64_t step,
    bool has_start, bool has_stop
) {
    if (step == 0) {
        k_raise("ValueError", "slice step cannot be zero");
        *start = 0;
        *stop = 0;
        return;
    }
    if (step > 0) {
        if (!has_start) {
            *start = 0;
        } else if (*start < 0) {
            *start += len;
            if (*start < 0) *start = 0;
        } else if (*start > len) {
            *start = len;
        }
        if (!has_stop) {
            *stop = len;
        } else if (*stop < 0) {
            *stop += len;
            if (*stop < 0) *stop = 0;
        } else if (*stop > len) {
            *stop = len;
        }
    } else {
        if (!has_start) {
            *start = len - 1;
        } else if (*start < 0) {
            *start += len;
            if (*start < 0) *start = -1;
        } else if (*start >= len) {
            *start = len - 1;
        }
        if (!has_stop) {
            *stop = -1;
        } else if (*stop < 0) {
            *stop += len;
            if (*stop < 0) *stop = -1;
        } else if (*stop >= len) {
            *stop = len - 1;
        }
    }
}

KList *k_list_slice(
    KList *list, int64_t start, int64_t stop, int64_t step,
    bool has_start, bool has_stop, bool has_step
) {
    if (!has_step) step = 1;
    k_slice_bounds(list->len, &start, &stop, step, has_start, has_stop);
    KList *result = k_list_new();
    if (step > 0) {
        for (int64_t i = start; i < stop; i += step) k_list_append(result, list->items[i]);
    } else {
        for (int64_t i = start; i > stop; i += step) k_list_append(result, list->items[i]);
    }
    return result;
}

KStr *k_str_slice(
    KStr *string, int64_t start, int64_t stop, int64_t step,
    bool has_start, bool has_stop, bool has_step
) {
    if (!has_step) step = 1;
    k_slice_bounds(string->len, &start, &stop, step, has_start, has_stop);
    if (string->len == 0) return k_str_new("");
    char *buffer = (char *)k_alloc((size_t)string->len + 1);
    int64_t count = 0;
    if (step > 0) {
        for (int64_t i = start; i < stop; i += step) buffer[count++] = string->data[i];
    } else {
        for (int64_t i = start; i > stop; i += step) buffer[count++] = string->data[i];
    }
    return k_str_bytes(buffer, (size_t)count);
}

KValue k_slice_dyn(
    KValue value, int64_t start, int64_t stop, int64_t step,
    bool has_start, bool has_stop, bool has_step
) {
    if (value.tag == K_LIST) {
        return k_from_list(k_list_slice(value.as.l, start, stop, step, has_start, has_stop, has_step));
    }
    if (value.tag == K_STR) {
        return k_from_str(k_str_slice(value.as.s, start, stop, step, has_start, has_stop, has_step));
    }
    k_raise("TypeError", "value is not sliceable");
    return k_none();
}

KValue k_getitem(KValue container, KValue index) {
    if (container.tag == K_DICT) {
        return k_dict_get(container.as.d, index);
    }
    if (container.tag == K_LIST) {
        if (index.tag != K_INT) {
            k_raise("TypeError", "list indices must be integers");
            return k_none();
        }
        return k_list_get(container.as.l, (int64_t)index.as.i);
    }
    if (container.tag == K_STR) {
        if (index.tag != K_INT) {
            k_raise("TypeError", "string indices must be integers");
            return k_none();
        }
        return k_from_str(k_str_char(container.as.s, (int64_t)index.as.i));
    }
    k_raise("TypeError", "value is not subscriptable");
    return k_none();
}

/* --------------------------------------------------------- list methods */

void k_list_reverse(KList *list) {
    for (int64_t i = 0, j = list->len - 1; i < j; ++i, --j) {
        KValue tmp = list->items[i];
        list->items[i] = list->items[j];
        list->items[j] = tmp;
    }
}

static void k_merge(KValue *a, KValue *tmp, int64_t left, int64_t mid, int64_t right, bool reverse) {
    int64_t i = left, j = mid, k = left;
    while (i < mid && j < right) {
        int order = k_order(a[i], a[j]);
        bool take_left = reverse ? order >= 0 : order <= 0;
        tmp[k++] = take_left ? a[i++] : a[j++];
    }
    while (i < mid) tmp[k++] = a[i++];
    while (j < right) tmp[k++] = a[j++];
    for (i = left; i < right; ++i) a[i] = tmp[i];
}

static void k_merge_sort(KValue *a, KValue *tmp, int64_t left, int64_t right, bool reverse) {
    if (right - left <= 1) return;
    int64_t mid = left + (right - left) / 2;
    k_merge_sort(a, tmp, left, mid, reverse);
    k_merge_sort(a, tmp, mid, right, reverse);
    k_merge(a, tmp, left, mid, right, reverse);
}

void k_list_sort(KList *list, bool reverse) {
    if (list->len < 2) return;
    KValue *tmp = (KValue *)k_alloc((size_t)list->len * sizeof(KValue));
    k_merge_sort(list->items, tmp, 0, list->len, reverse);
}

KValue k_list_pop(KList *list, int argc, KValue *argv) {
    int64_t index = list->len - 1;
    if (argc > 0) index = k_as_int64(argv[0]);
    if (index < 0) index += list->len;
    if (index < 0 || index >= list->len) {
        k_raise("IndexError", "pop index out of range");
        return k_none();
    }
    KValue value = list->items[index];
    for (int64_t i = index; i + 1 < list->len; ++i) list->items[i] = list->items[i + 1];
    --list->len;
    return value;
}

void k_list_insert(KList *list, int64_t index, KValue value) {
    if (index < 0) index += list->len;
    if (index < 0) index = 0;
    if (index > list->len) index = list->len;
    k_list_append(list, k_none());
    for (int64_t i = list->len - 1; i > index; --i) list->items[i] = list->items[i - 1];
    list->items[index] = value;
}

bool k_list_remove(KList *list, KValue value) {
    for (int64_t i = 0; i < list->len; ++i) {
        if (k_equal(list->items[i], value)) {
            for (int64_t j = i; j + 1 < list->len; ++j) list->items[j] = list->items[j + 1];
            --list->len;
            return true;
        }
    }
    k_raise("ValueError", "list.remove(x): x not in list");
    return false;
}

int64_t k_list_index(KList *list, KValue value) {
    for (int64_t i = 0; i < list->len; ++i) {
        if (k_equal(list->items[i], value)) return i;
    }
    k_raise("ValueError", "value is not in list");
    return -1;
}

int64_t k_list_count(KList *list, KValue value) {
    int64_t count = 0;
    for (int64_t i = 0; i < list->len; ++i) {
        if (k_equal(list->items[i], value)) ++count;
    }
    return count;
}

/* ----------------------------------------------------- string methods */

static bool k_char_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

static bool k_char_in(char c, KStr *chars) {
    for (int64_t i = 0; i < chars->len; ++i) if (chars->data[i] == c) return true;
    return false;
}

KStr *k_str_lower(KStr *string) {
    char *buffer = (char *)k_alloc((size_t)string->len + 1);
    for (int64_t i = 0; i < string->len; ++i) {
        char c = string->data[i];
        buffer[i] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
    }
    return k_str_bytes(buffer, (size_t)string->len);
}

KStr *k_str_upper(KStr *string) {
    char *buffer = (char *)k_alloc((size_t)string->len + 1);
    for (int64_t i = 0; i < string->len; ++i) {
        char c = string->data[i];
        buffer[i] = (c >= 'a' && c <= 'z') ? (char)(c - 32) : c;
    }
    return k_str_bytes(buffer, (size_t)string->len);
}

KStr *k_str_strip(KStr *string, KStr *chars, bool left, bool right) {
    int64_t begin = 0, end = string->len;
    if (left) {
        while (begin < end && (chars ? k_char_in(string->data[begin], chars) : k_char_space(string->data[begin]))) ++begin;
    }
    if (right) {
        while (end > begin && (chars ? k_char_in(string->data[end - 1], chars) : k_char_space(string->data[end - 1]))) --end;
    }
    return k_str_bytes(string->data + begin, (size_t)(end - begin));
}

KList *k_str_split(KStr *string, KStr *sep, int64_t maxsplit) {
    KList *result = k_list_new();
    if (sep != (KStr *)0 && sep->len > 0) {
        int64_t start = 0, splits = 0;
        for (int64_t i = 0; i + sep->len <= string->len;) {
            if ((maxsplit >= 0 && splits >= maxsplit)) break;
            if (k_memcmp(string->data + i, sep->data, (size_t)sep->len) == 0) {
                k_list_append(result, k_from_str(k_str_bytes(string->data + start, (size_t)(i - start))));
                i += sep->len;
                start = i;
                ++splits;
            } else {
                ++i;
            }
        }
        k_list_append(result, k_from_str(k_str_bytes(string->data + start, (size_t)(string->len - start))));
        return result;
    }
    int64_t i = 0, splits = 0;
    while (i < string->len) {
        while (i < string->len && k_char_space(string->data[i])) ++i;
        if (i >= string->len) break;
        if (maxsplit >= 0 && splits >= maxsplit) {
            k_list_append(result, k_from_str(k_str_bytes(string->data + i, (size_t)(string->len - i))));
            return result;
        }
        int64_t start = i;
        while (i < string->len && !k_char_space(string->data[i])) ++i;
        k_list_append(result, k_from_str(k_str_bytes(string->data + start, (size_t)(i - start))));
        ++splits;
    }
    return result;
}

KStr *k_str_join(KStr *sep, KValue iterable) {
    KList *items = k_iterable_list(iterable);
    KStr *result = k_str_new("");
    for (int64_t i = 0; i < items->len; ++i) {
        if (i > 0) result = k_str_concat(result, sep);
        result = k_str_concat(result, k_to_str(items->items[i]));
    }
    return result;
}

KStr *k_str_replace(KStr *string, KStr *old, KStr *new_text, int64_t count) {
    if (old->len == 0) return string;
    KStr *result = k_str_new("");
    int64_t i = 0, replaced = 0;
    while (i < string->len) {
        bool match = (count < 0 || replaced < count)
            && i + old->len <= string->len
            && k_memcmp(string->data + i, old->data, (size_t)old->len) == 0;
        if (match) {
            result = k_str_concat(result, new_text);
            i += old->len;
            ++replaced;
        } else {
            result = k_str_concat(result, k_str_bytes(string->data + i, 1));
            ++i;
        }
    }
    return result;
}

bool k_str_startswith(KStr *string, KStr *prefix) {
    if (prefix->len > string->len) return false;
    return k_memcmp(string->data, prefix->data, (size_t)prefix->len) == 0;
}

bool k_str_endswith(KStr *string, KStr *suffix) {
    if (suffix->len > string->len) return false;
    return k_memcmp(string->data + string->len - suffix->len, suffix->data, (size_t)suffix->len) == 0;
}

int64_t k_str_find(KStr *string, KStr *needle, int64_t start, int64_t end, bool reverse) {
    if (start < 0) start += string->len;
    if (start < 0) start = 0;
    if (start > string->len) start = string->len;
    if (end < 0) end += string->len;
    if (end > string->len) end = string->len;
    if (end < start) return -1;
    if (needle->len == 0) return reverse ? end : start;
    if (needle->len > end - start) return -1;
    if (reverse) {
        for (int64_t i = end - needle->len; i >= start; --i) {
            if (k_memcmp(string->data + i, needle->data, (size_t)needle->len) == 0) return i;
        }
    } else {
        for (int64_t i = start; i + needle->len <= end; ++i) {
            if (k_memcmp(string->data + i, needle->data, (size_t)needle->len) == 0) return i;
        }
    }
    return -1;
}

int64_t k_str_count(KStr *string, KStr *needle) {
    if (needle->len == 0) return 0;
    int64_t count = 0;
    for (int64_t i = 0; i + needle->len <= string->len;) {
        if (k_memcmp(string->data + i, needle->data, (size_t)needle->len) == 0) {
            ++count;
            i += needle->len;
        } else {
            ++i;
        }
    }
    return count;
}

KStr *k_str_capitalize(KStr *string) {
    char *buffer = (char *)k_alloc((size_t)string->len + 1);
    for (int64_t i = 0; i < string->len; ++i) {
        char c = string->data[i];
        if (i == 0) {
            buffer[i] = (c >= 'a' && c <= 'z') ? (char)(c - 32) : c;
        } else {
            buffer[i] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
        }
    }
    return k_str_bytes(buffer, (size_t)string->len);
}

KStr *k_str_zfill(KStr *string, int64_t width) {
    if (string->len >= width) return string;
    int64_t pad = width - string->len;
    char *buffer = (char *)k_alloc((size_t)width + 1);
    int64_t n = 0;
    bool negative = string->len > 0 && (string->data[0] == '-' || string->data[0] == '+');
    if (negative) buffer[n++] = string->data[0];
    for (int64_t i = 0; i < pad; ++i) buffer[n++] = '0';
    for (int64_t i = negative ? 1 : 0; i < string->len; ++i) buffer[n++] = string->data[i];
    return k_str_bytes(buffer, (size_t)n);
}

KValue k_builtin_str_method(KStr *string, const char *name, int argc, KValue *argv, KDict *kwargs) {
    (void)kwargs;
    if (k_cstr_eq(name, "upper")) return k_from_str(k_str_upper(string));
    if (k_cstr_eq(name, "lower")) return k_from_str(k_str_lower(string));
    if (k_cstr_eq(name, "capitalize")) return k_from_str(k_str_capitalize(string));
    if (k_cstr_eq(name, "strip") || k_cstr_eq(name, "lstrip") || k_cstr_eq(name, "rstrip")) {
        KStr *chars = (argc > 0 && argv[0].tag == K_STR) ? argv[0].as.s : (KStr *)0;
        bool left = !k_cstr_eq(name, "rstrip");
        bool right = !k_cstr_eq(name, "lstrip");
        return k_from_str(k_str_strip(string, chars, left, right));
    }
    if (k_cstr_eq(name, "split") || k_cstr_eq(name, "rsplit")) {
        KStr *sep = (argc > 0 && argv[0].tag == K_STR) ? argv[0].as.s : (KStr *)0;
        int64_t maxsplit = argc > 1 ? k_as_int64(argv[1]) : -1;
        return k_from_list(k_str_split(string, sep, maxsplit));
    }
    if (k_cstr_eq(name, "splitlines")) {
        KList *result = k_list_new();
        int64_t start = 0;
        for (int64_t i = 0; i < string->len; ++i) {
            if (string->data[i] == '\n' || string->data[i] == '\r') {
                k_list_append(result, k_from_str(k_str_bytes(string->data + start, (size_t)(i - start))));
                if (string->data[i] == '\r' && i + 1 < string->len && string->data[i + 1] == '\n') ++i;
                start = i + 1;
            }
        }
        if (start < string->len) {
            k_list_append(result, k_from_str(k_str_bytes(string->data + start, (size_t)(string->len - start))));
        }
        return k_from_list(result);
    }
    if (k_cstr_eq(name, "join")) {
        return k_from_str(k_str_join(string, k_arg_at(argc, argv, 0, k_none())));
    }
    if (k_cstr_eq(name, "replace")) {
        KStr *old = k_arg_at(argc, argv, 0, k_from_str(k_str_new(""))).as.s;
        KStr *new_text = k_arg_at(argc, argv, 1, k_from_str(k_str_new(""))).as.s;
        int64_t count = argc > 2 ? k_as_int64(argv[2]) : -1;
        return k_from_str(k_str_replace(string, old, new_text, count));
    }
    if (k_cstr_eq(name, "startswith") || k_cstr_eq(name, "endswith")) {
        KStr *affix = k_arg_at(argc, argv, 0, k_from_str(k_str_new(""))).as.s;
        bool result = k_cstr_eq(name, "startswith")
            ? k_str_startswith(string, affix)
            : k_str_endswith(string, affix);
        return k_from_bool(result);
    }
    if (k_cstr_eq(name, "find") || k_cstr_eq(name, "rfind") || k_cstr_eq(name, "index") || k_cstr_eq(name, "rindex")) {
        KStr *needle = k_arg_at(argc, argv, 0, k_from_str(k_str_new(""))).as.s;
        int64_t start = k_arg_i64(argc, argv, 1, 0);
        int64_t end = k_arg_i64(argc, argv, 2, string->len);
        bool reverse = k_cstr_eq(name, "rfind") || k_cstr_eq(name, "rindex");
        int64_t found = k_str_find(string, needle, start, end, reverse);
        if (found < 0 && (k_cstr_eq(name, "index") || k_cstr_eq(name, "rindex"))) {
            k_raise("ValueError", "substring not found");
        }
        return k_from_int64(found);
    }
    if (k_cstr_eq(name, "count")) {
        KStr *needle = k_arg_at(argc, argv, 0, k_from_str(k_str_new(""))).as.s;
        return k_from_int64(k_str_count(string, needle));
    }
    if (k_cstr_eq(name, "isdigit") || k_cstr_eq(name, "isalpha") || k_cstr_eq(name, "isalnum") || k_cstr_eq(name, "isspace")) {
        bool any = false, ok = true;
        for (int64_t i = 0; i < string->len; ++i) {
            char c = string->data[i];
            bool digit = c >= '0' && c <= '9';
            bool alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
            bool space = k_char_space(c);
            bool match = k_cstr_eq(name, "isdigit") ? digit
                : k_cstr_eq(name, "isalpha") ? alpha
                : k_cstr_eq(name, "isalnum") ? (digit || alpha)
                : space;
            if (match) any = true; else ok = false;
        }
        return k_from_bool(any && ok);
    }
    if (k_cstr_eq(name, "isupper") || k_cstr_eq(name, "islower")) {
        bool any = false, ok = true;
        for (int64_t i = 0; i < string->len; ++i) {
            char c = string->data[i];
            if (c >= 'a' && c <= 'z') {
                any = true;
                if (k_cstr_eq(name, "isupper")) ok = false;
            } else if (c >= 'A' && c <= 'Z') {
                any = true;
                if (k_cstr_eq(name, "islower")) ok = false;
            }
        }
        return k_from_bool(any && ok);
    }
    if (k_cstr_eq(name, "zfill")) {
        return k_from_str(k_str_zfill(string, k_arg_i64(argc, argv, 0, 0)));
    }
    k_raise("AttributeError", "string has no such method");
    return k_none();
}

KValue k_builtin_dict_method(KDict *dict, const char *name, int argc, KValue *argv, KDict *kwargs) {
    (void)kwargs;
    if (k_cstr_eq(name, "get")) {
        KValue key = k_arg_at(argc, argv, 0, k_none());
        KValue fallback = k_arg_at(argc, argv, 1, k_none());
        return k_dict_get_default(dict, key, fallback);
    }
    if (k_cstr_eq(name, "keys")) return k_from_list(k_dict_keys(dict));
    if (k_cstr_eq(name, "values")) return k_from_list(k_dict_values(dict));
    if (k_cstr_eq(name, "items")) {
        KList *result = k_list_new();
        for (int64_t i = 0; i < dict->order->len; ++i) {
            KValue key = dict->order->items[i];
            KList *pair = k_list_new();
            k_list_append(pair, key);
            k_list_append(pair, k_dict_get(dict, key));
            k_list_append(result, k_from_list(pair));
        }
        return k_from_list(result);
    }
    if (k_cstr_eq(name, "setdefault")) {
        KValue key = k_arg_at(argc, argv, 0, k_none());
        KValue fallback = k_arg_at(argc, argv, 1, k_none());
        KEntry *entry = k_dict_find(dict, key);
        if (entry != (KEntry *)0 && entry->used) return entry->value;
        k_dict_set(dict, key, fallback);
        return fallback;
    }
    if (k_cstr_eq(name, "pop")) {
        KValue key = k_arg_at(argc, argv, 0, k_none());
        KEntry *entry = k_dict_find(dict, key);
        if (entry != (KEntry *)0 && entry->used) {
            KValue value = entry->value;
            k_dict_delete(dict, key);
            return value;
        }
        if (argc > 1) return argv[1];
        k_raise("KeyError", "key not found");
        return k_none();
    }
    if (k_cstr_eq(name, "popitem")) {
        if (dict->order->len > 0) {
            KValue key = dict->order->items[dict->order->len - 1];
            KList *pair = k_list_new();
            k_list_append(pair, key);
            k_list_append(pair, k_dict_get(dict, key));
            k_dict_delete(dict, key);
            return k_from_list(pair);
        }
        k_raise("KeyError", "popitem(): dictionary is empty");
        return k_none();
    }
    if (k_cstr_eq(name, "update")) {
        KValue other = k_arg_at(argc, argv, 0, k_none());
        if (other.tag != K_NONE) k_dict_update(dict, k_as_dict(other));
        return k_none();
    }
    if (k_cstr_eq(name, "clear")) {
        for (int64_t i = 0; i < dict->cap; ++i) {
            dict->entries[i].used = false;
            dict->entries[i].deleted = false;
        }
        dict->len = 0;
        dict->order->len = 0;
        return k_none();
    }
    if (k_cstr_eq(name, "copy")) return k_from_dict(k_dict_copy(dict));
    k_raise("AttributeError", "dict has no such method");
    return k_none();
}

KValue k_builtin_list_method(KList *list, const char *name, int argc, KValue *argv, KDict *kwargs) {
    (void)kwargs;
    if (k_cstr_eq(name, "append")) {
        k_list_append(list, k_arg_at(argc, argv, 0, k_none()));
        return k_none();
    }
    if (k_cstr_eq(name, "extend")) {
        KValue source = k_arg_at(argc, argv, 0, k_none());
        k_list_extend(list, k_iterable_list(source));
        return k_none();
    }
    if (k_cstr_eq(name, "insert")) {
        k_list_insert(list, k_arg_i64(argc, argv, 0, 0), k_arg_at(argc, argv, 1, k_none()));
        return k_none();
    }
    if (k_cstr_eq(name, "pop")) return k_list_pop(list, argc, argv);
    if (k_cstr_eq(name, "remove")) {
        k_list_remove(list, k_arg_at(argc, argv, 0, k_none()));
        return k_none();
    }
    if (k_cstr_eq(name, "index")) return k_from_int64(k_list_index(list, k_arg_at(argc, argv, 0, k_none())));
    if (k_cstr_eq(name, "count")) return k_from_int64(k_list_count(list, k_arg_at(argc, argv, 0, k_none())));
    if (k_cstr_eq(name, "reverse")) { k_list_reverse(list); return k_none(); }
    if (k_cstr_eq(name, "sort")) {
        bool reverse = false;
        if (argc > 0 && argv[0].tag == K_BOOL) reverse = argv[0].as.b;
        if (kwargs != (KDict *)0) {
            KValue flag = k_dict_get(kwargs, k_from_str(k_str_new("reverse")));
            if (flag.tag != K_NONE) reverse = k_truthy(flag);
        }
        k_list_sort(list, reverse);
        return k_none();
    }
    if (k_cstr_eq(name, "clear")) { list->len = 0; return k_none(); }
    if (k_cstr_eq(name, "copy")) {
        KList *result = k_list_new();
        k_list_extend(result, list);
        return k_from_list(result);
    }
    k_raise("AttributeError", "list has no such method");
    return k_none();
}

KValue k_builtin_method(KValue self, const char *name, int argc, KValue *argv, KDict *kwargs) {
    if (self.tag == K_LIST) return k_builtin_list_method(self.as.l, name, argc, argv, kwargs);
    if (self.tag == K_DICT) return k_builtin_dict_method(self.as.d, name, argc, argv, kwargs);
    if (self.tag == K_STR) return k_builtin_str_method(self.as.s, name, argc, argv, kwargs);
    k_raise("AttributeError", "value has no built-in methods");
    return k_none();
}

/* ------------------------------------------------------ builtin functions */

KValue k_abs(KValue value) {
    if (value.tag == K_INT) return k_from_int64(value.as.i < 0 ? -value.as.i : value.as.i);
    if (value.tag == K_FLOAT) return k_from_double(value.as.f < 0.0 ? -value.as.f : value.as.f);
    if (value.tag == K_BOOL) return k_from_int64(value.as.b ? 1 : 0);
    k_raise("TypeError", "bad operand type for abs()");
    return k_none();
}

static KValue k_minmax(int argc, KValue *argv, bool want_max) {
    KList *items;
    KList *owned = (KList *)0;
    if (argc == 1) {
        owned = k_iterable_list(argv[0]);
        items = owned;
    } else {
        owned = k_list_new();
        for (int i = 0; i < argc; ++i) k_list_append(owned, argv[i]);
        items = owned;
    }
    if (items->len == 0) {
        k_raise("ValueError", "min()/max() arg is an empty sequence");
        return k_none();
    }
    KValue best = items->items[0];
    for (int64_t i = 1; i < items->len; ++i) {
        int order = k_order(items->items[i], best);
        if (want_max ? order > 0 : order < 0) best = items->items[i];
    }
    return best;
}

KValue k_builtin_min(int argc, KValue *argv) { return k_minmax(argc, argv, false); }
KValue k_builtin_max(int argc, KValue *argv) { return k_minmax(argc, argv, true); }

KValue k_builtin_sum(KValue iterable, KValue start) {
    KList *items = k_iterable_list(iterable);
    KValue total = start;
    if (total.tag == K_NONE) total = k_from_int64(0);
    for (int64_t i = 0; i < items->len; ++i) total = k_add(total, items->items[i]);
    return total;
}

int64_t k_sum_int_list(KList *list) {
    int64_t total = 0;
    for (int64_t i = 0; i < list->len; ++i) total += k_as_int64(list->items[i]);
    return total;
}

double k_sum_float_list(KList *list) {
    double total = 0.0;
    for (int64_t i = 0; i < list->len; ++i) total += k_as_double(list->items[i]);
    return total;
}

KValue k_builtin_sorted(KValue iterable, bool reverse) {
    KList *items = k_iterable_list(iterable);
    k_list_sort(items, reverse);
    return k_from_list(items);
}

KValue k_builtin_reversed(KValue iterable) {
    KList *items = k_iterable_list(iterable);
    k_list_reverse(items);
    return k_from_list(items);
}

KValue k_builtin_enumerate(KValue iterable, int64_t start) {
    KList *items = k_iterable_list(iterable);
    KList *result = k_list_new();
    for (int64_t i = 0; i < items->len; ++i) {
        KList *pair = k_list_new();
        k_list_append(pair, k_from_int64(start + i));
        k_list_append(pair, items->items[i]);
        k_list_append(result, k_from_list(pair));
    }
    return k_from_list(result);
}

KValue k_builtin_zip(int argc, KValue *argv) {
    KList **lists = (KList **)k_alloc((size_t)(argc > 0 ? argc : 1) * sizeof(KList *));
    int64_t shortest = -1;
    for (int i = 0; i < argc; ++i) {
        lists[i] = k_iterable_list(argv[i]);
        if (shortest < 0 || lists[i]->len < shortest) shortest = lists[i]->len;
    }
    KList *result = k_list_new();
    if (shortest < 0) shortest = 0;
    for (int64_t i = 0; i < shortest; ++i) {
        KList *row = k_list_new();
        for (int j = 0; j < argc; ++j) k_list_append(row, lists[j]->items[i]);
        k_list_append(result, k_from_list(row));
    }
    return k_from_list(result);
}

KValue k_builtin_any(KValue iterable, bool want_all) {
    KList *items = k_iterable_list(iterable);
    for (int64_t i = 0; i < items->len; ++i) {
        bool truth = k_truthy(items->items[i]);
        if (want_all ? !truth : truth) return k_from_bool(!want_all);
    }
    return k_from_bool(want_all);
}

KValue k_builtin_round(KValue value, int argc, KValue *argv) {
    double number = k_as_double(value);
    if (argc < 1 || (argc == 1 && argv[0].tag == K_NONE)) {
        double floor_value = k_floor_f64(number);
        double fraction = number - floor_value;
        double rounded = fraction >= 0.5 ? floor_value + 1.0 : floor_value;
        return k_from_int64((int64_t)rounded);
    }
    int64_t digits = k_as_int64(argv[0]);
    double scale = 1.0;
    if (digits > 0) for (int64_t i = 0; i < digits; ++i) scale *= 10.0;
    else for (int64_t i = 0; i < -digits; ++i) scale /= 10.0;
    double scaled = number * scale;
    double floor_value = k_floor_f64(scaled);
    double rounded = (scaled - floor_value) >= 0.5 ? floor_value + 1.0 : floor_value;
    return k_from_double(rounded / scale);
}

KValue k_builtin_divmod(KValue a, KValue b) {
    KValue quotient = k_floordiv(a, b);
    KValue remainder = k_mod(a, b);
    KList *pair = k_list_new();
    k_list_append(pair, quotient);
    k_list_append(pair, remainder);
    return k_from_list(pair);
}

KValue k_builtin_chr(int64_t code) {
    if (code < 0 || code > 255) {
        k_raise("ValueError", "chr() arg not in range");
        return k_from_str(k_str_new(""));
    }
    char c = (char)code;
    return k_from_str(k_str_bytes(&c, 1));
}

int64_t k_builtin_ord(KStr *string) {
    if (string->len != 1) {
        k_raise("TypeError", "ord() expected a character");
        return 0;
    }
    return (int64_t)(unsigned char)string->data[0];
}

static KStr *k_repr_str(KValue value) {
    if (value.tag == K_STR) {
        KStr *result = k_str_new("'");
        for (int64_t i = 0; i < value.as.s->len; ++i) {
            char c = value.as.s->data[i];
            if (c == '\\' || c == '\'') {
                char buffer[2] = { '\\', c };
                result = k_str_concat(result, k_str_bytes(buffer, 2));
            } else if (c == '\n') {
                result = k_str_concat(result, k_str_new("\\n"));
            } else if (c == '\t') {
                result = k_str_concat(result, k_str_new("\\t"));
            } else {
                result = k_str_concat(result, k_str_bytes(&c, 1));
            }
        }
        return k_str_concat(result, k_str_new("'"));
    }
    return k_to_str(value);
}

KValue k_builtin_repr(KValue value) {
    return k_from_str(k_repr_str(value));
}

KValue k_builtin_map(KValue fn, KValue iterable) {
    KList *items = k_iterable_list(iterable);
    KList *result = k_list_new();
    for (int64_t i = 0; i < items->len; ++i) {
        KValue arg = items->items[i];
        KValue mapped = k_call_function_value(fn, 1, &arg, k_dict_new());
        if (k_exc_active) break;
        k_list_append(result, mapped);
    }
    return k_from_list(result);
}

KValue k_builtin_filter(KValue fn, KValue iterable) {
    KList *items = k_iterable_list(iterable);
    KList *result = k_list_new();
    for (int64_t i = 0; i < items->len; ++i) {
        KValue item = items->items[i];
        bool keep;
        if (fn.tag == K_NONE) {
            keep = k_truthy(item);
        } else {
            KValue mapped = k_call_function_value(fn, 1, &item, k_dict_new());
            if (k_exc_active) break;
            keep = k_truthy(mapped);
        }
        if (keep) k_list_append(result, item);
    }
    return k_from_list(result);
}

/* ------------------------------------------------------------ math module */

double k_math_fabs(double x) { return x < 0.0 ? -x : x; }

double k_math_sqrt(double x) {
    if (x < 0.0) { k_raise("ValueError", "math domain error"); return 0.0; }
    if (x == 0.0) return 0.0;
    double guess = x > 1.0 ? x : 1.0;
    for (int i = 0; i < 64; ++i) {
        double next = 0.5 * (guess + x / guess);
        if (k_math_fabs(next - guess) < 1e-15) { guess = next; break; }
        guess = next;
    }
    return guess;
}

double k_math_ceil(double x) {
    double floor_value = k_floor_f64(x);
    return floor_value == x ? x : floor_value + 1.0;
}

double k_math_trunc(double x) { return (double)(int64_t)x; }

double k_math_exp(double x) {
    if (x == 0.0) return 1.0;
    if (x < -745.0) return 0.0;
    if (x > 709.0) { k_raise("OverflowError", "math range error"); return 0.0; }
    const double ln2 = 0.69314718055994530942;
    int64_t k = (int64_t)k_floor_f64(x / ln2 + 0.5);
    double r = x - (double)k * ln2;
    double term = 1.0, sum = 1.0;
    for (int i = 1; i < 32; ++i) {
        term *= r / (double)i;
        sum += term;
    }
    if (k > 0) for (int64_t i = 0; i < k; ++i) sum *= 2.0;
    else for (int64_t i = 0; i < -k; ++i) sum *= 0.5;
    return sum;
}

double k_math_log(double x) {
    if (x <= 0.0) { k_raise("ValueError", "math domain error"); return 0.0; }
    const double ln2 = 0.69314718055994530942;
    int64_t exponent = 0;
    while (x >= 2.0) { x *= 0.5; ++exponent; }
    while (x < 1.0) { x *= 2.0; --exponent; }
    double t = (x - 1.0) / (x + 1.0);
    double t2 = t * t, term = t, sum = 0.0;
    for (int i = 0; i < 48; ++i) {
        sum += term / (double)(2 * i + 1);
        term *= t2;
    }
    return 2.0 * sum + (double)exponent * ln2;
}

double k_math_log2(double x) { return k_math_log(x) / 0.69314718055994530942; }
double k_math_log10(double x) { return k_math_log(x) / 2.30258509299404568402; }

static double k_math_reduce_angle(double x) {
    const double tau = 6.28318530717958647692;
    int64_t turns = (int64_t)k_floor_f64(x / tau + 0.5);
    return x - (double)turns * tau;
}

double k_math_sin(double x) {
    x = k_math_reduce_angle(x);
    double term = x, sum = x;
    for (int i = 1; i < 18; ++i) {
        term *= -x * x / (double)((2 * i) * (2 * i + 1));
        sum += term;
    }
    return sum;
}

double k_math_cos(double x) {
    x = k_math_reduce_angle(x);
    double term = 1.0, sum = 1.0;
    for (int i = 1; i < 18; ++i) {
        term *= -x * x / (double)((2 * i - 1) * (2 * i));
        sum += term;
    }
    return sum;
}

double k_math_tan(double x) {
    double c = k_math_cos(x);
    if (c == 0.0) { k_raise("ValueError", "math domain error"); return 0.0; }
    return k_math_sin(x) / c;
}

double k_math_atan(double x) {
    const double half_pi = 1.57079632679489661923;
    if (x < 0.0) return -k_math_atan(-x);
    if (x > 1.0) return half_pi - k_math_atan(1.0 / x);
    double sum = 0.0, term = x, x2 = x * x;
    for (int i = 0; i < 64; ++i) {
        sum += term / (double)(2 * i + 1);
        term *= -x2;
    }
    return sum;
}

double k_math_atan2(double y, double x) {
    const double pi = 3.14159265358979323846;
    if (x > 0.0) return k_math_atan(y / x);
    if (x < 0.0) return y >= 0.0 ? k_math_atan(y / x) + pi : k_math_atan(y / x) - pi;
    if (y > 0.0) return pi / 2.0;
    if (y < 0.0) return -pi / 2.0;
    return 0.0;
}

double k_math_asin(double x) {
    if (x < -1.0 || x > 1.0) { k_raise("ValueError", "math domain error"); return 0.0; }
    return k_math_atan2(x, k_math_sqrt(1.0 - x * x));
}

double k_math_acos(double x) {
    if (x < -1.0 || x > 1.0) { k_raise("ValueError", "math domain error"); return 0.0; }
    return 1.57079632679489661923 - k_math_asin(x);
}

double k_math_hypot(double x, double y) { return k_math_sqrt(x * x + y * y); }
double k_math_degrees(double x) { return x * 57.2957795130823208768; }
double k_math_radians(double x) { return x * 0.01745329251994329577; }
double k_math_copysign(double x, double y) { return (y < 0.0) ? -k_math_fabs(x) : k_math_fabs(x); }
bool k_math_isnan(double x) { return x != x; }
bool k_math_isinf(double x) { return !(x != x) && (x - x) != 0.0; }
bool k_math_isfinite(double x) { return !(x != x) && (x - x) == 0.0; }

int64_t k_math_gcd(int64_t a, int64_t b) {
    a = a < 0 ? -a : a;
    b = b < 0 ? -b : b;
    while (b != 0) { int64_t t = a % b; a = b; b = t; }
    return a;
}

int64_t k_math_lcm(int64_t a, int64_t b) {
    if (a == 0 || b == 0) return 0;
    int64_t g = k_math_gcd(a, b);
    int64_t result = (a / g) * b;
    return result < 0 ? -result : result;
}

int64_t k_math_factorial(int64_t n) {
    if (n < 0) { k_raise("ValueError", "factorial() not defined for negative values"); return 0; }
    int64_t result = 1;
    for (int64_t i = 2; i <= n; ++i) result *= i;
    return result;
}

int64_t k_math_isqrt(int64_t n) {
    if (n < 0) { k_raise("ValueError", "isqrt() argument must be nonnegative"); return 0; }
    int64_t x = n, y = (x + 1) / 2;
    while (y < x) { x = y; y = (x + n / x) / 2; }
    return x;
}

int64_t k_math_comb(int64_t n, int64_t k) {
    if (n < 0 || k < 0 || k > n) return 0;
    if (k > n - k) k = n - k;
    int64_t result = 1;
    for (int64_t i = 1; i <= k; ++i) result = result * (n - k + i) / i;
    return result;
}

int64_t k_math_perm(int64_t n, int64_t k) {
    if (n < 0 || k < 0 || k > n) return 0;
    int64_t result = 1;
    for (int64_t i = 0; i < k; ++i) result *= n - i;
    return result;
}

/* ---------------------------------------------------------- random module */

static uint64_t k_rng_state = 0x9e3779b97f4a7c15ull;

void k_random_seed(uint64_t seed) {
    k_rng_state = seed ? seed : 0x9e3779b97f4a7c15ull;
}

static uint64_t k_random_next(void) {
    uint64_t x = k_rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    k_rng_state = x;
    return x * 2685821657736338717ull;
}

double k_random_random(void) {
    return (double)(k_random_next() >> 11) / 9007199254740992.0;
}

int64_t k_random_randint(int64_t a, int64_t b) {
    if (b < a) { int64_t t = a; a = b; b = t; }
    uint64_t span = (uint64_t)(b - a) + 1u;
    return a + (int64_t)(k_random_next() % span);
}

int64_t k_random_randrange(int64_t start, int64_t stop, int64_t step) {
    if (step == 0) { k_raise("ValueError", "randrange() step cannot be zero"); return 0; }
    int64_t n;
    if (step > 0) {
        if (stop <= start) { k_raise("ValueError", "empty range for randrange()"); return 0; }
        n = (stop - start + step - 1) / step;
    } else {
        if (stop >= start) { k_raise("ValueError", "empty range for randrange()"); return 0; }
        n = (start - stop + (-step) - 1) / (-step);
    }
    return start + (int64_t)(k_random_next() % (uint64_t)n) * step;
}

KValue k_random_choice(KValue sequence) {
    KList *items = k_iterable_list(sequence);
    if (items->len == 0) { k_raise("IndexError", "cannot choose from an empty sequence"); return k_none(); }
    return items->items[k_random_next() % (uint64_t)items->len];
}

void k_random_shuffle(KList *list) {
    for (int64_t i = list->len - 1; i > 0; --i) {
        int64_t j = (int64_t)(k_random_next() % (uint64_t)(i + 1));
        KValue tmp = list->items[i];
        list->items[i] = list->items[j];
        list->items[j] = tmp;
    }
}

double k_random_uniform(double a, double b) { return a + (b - a) * k_random_random(); }

double k_random_gauss(double mu, double sigma) {
    double u1 = k_random_random(), u2 = k_random_random();
    if (u1 < 1e-12) u1 = 1e-12;
    double z = k_math_sqrt(-2.0 * k_math_log(u1)) * k_math_cos(6.28318530717958647692 * u2);
    return mu + sigma * z;
}

/* ------------------------------------------------------------ json module */

static KStr *k_json_escape(KStr *text) {
    KStr *result = k_str_new("\"");
    for (int64_t i = 0; i < text->len; ++i) {
        char c = text->data[i];
        if (c == '"') result = k_str_concat(result, k_str_new("\\\""));
        else if (c == '\\') result = k_str_concat(result, k_str_new("\\\\"));
        else if (c == '\n') result = k_str_concat(result, k_str_new("\\n"));
        else if (c == '\r') result = k_str_concat(result, k_str_new("\\r"));
        else if (c == '\t') result = k_str_concat(result, k_str_new("\\t"));
        else result = k_str_concat(result, k_str_bytes(&c, 1));
    }
    return k_str_concat(result, k_str_new("\""));
}

static KStr *k_json_encode(KValue value) {
    switch (value.tag) {
        case K_NONE: return k_str_new("null");
        case K_BOOL: return k_str_new(value.as.b ? "true" : "false");
        case K_INT: return k_i64_str(value.as.i);
        case K_FLOAT: {
            KStr *text = k_f64_str(value.as.f);
            bool has_point = false;
            for (int64_t i = 0; i < text->len; ++i) if (text->data[i] == '.') has_point = true;
            return has_point ? text : k_str_concat(text, k_str_new(".0"));
        }
        case K_STR: return k_json_escape(value.as.s);
        case K_LIST: {
            KStr *result = k_str_new("[");
            for (int64_t i = 0; i < value.as.l->len; ++i) {
                if (i > 0) result = k_str_concat(result, k_str_new(", "));
                result = k_str_concat(result, k_json_encode(value.as.l->items[i]));
            }
            return k_str_concat(result, k_str_new("]"));
        }
        case K_DICT: {
            KStr *result = k_str_new("{");
            KDict *dict = value.as.d;
            for (int64_t i = 0; i < dict->order->len; ++i) {
                if (i > 0) result = k_str_concat(result, k_str_new(", "));
                KValue key = dict->order->items[i];
                result = k_str_concat(result, k_json_escape(k_to_str(key)));
                result = k_str_concat(result, k_str_new(": "));
                result = k_str_concat(result, k_json_encode(k_dict_get(dict, key)));
            }
            return k_str_concat(result, k_str_new("}"));
        }
        default: return k_str_new("null");
    }
}

KStr *k_json_dumps(KValue value) { return k_json_encode(value); }

typedef struct {
    KStr *text;
    int64_t pos;
} KJsonParser;

static void k_json_skip(KJsonParser *parser) {
    while (parser->pos < parser->text->len && k_char_space(parser->text->data[parser->pos])) {
        ++parser->pos;
    }
}

static KValue k_json_parse_value(KJsonParser *parser);

static KStr *k_json_parse_string(KJsonParser *parser) {
    if (parser->pos >= parser->text->len || parser->text->data[parser->pos] != '"') {
        k_raise("ValueError", "json: expected string");
        return k_str_new("");
    }
    ++parser->pos;
    KStr *result = k_str_new("");
    while (parser->pos < parser->text->len) {
        char c = parser->text->data[parser->pos++];
        if (c == '"') return result;
        if (c == '\\' && parser->pos < parser->text->len) {
            char esc = parser->text->data[parser->pos++];
            if (esc == 'n') result = k_str_concat(result, k_str_new("\n"));
            else if (esc == 't') result = k_str_concat(result, k_str_new("\t"));
            else if (esc == 'r') result = k_str_concat(result, k_str_new("\r"));
            else if (esc == 'b') result = k_str_concat(result, k_str_new("\b"));
            else if (esc == 'f') result = k_str_concat(result, k_str_new("\f"));
            else if (esc == 'u') {
                int64_t code = 0;
                for (int i = 0; i < 4 && parser->pos < parser->text->len; ++i) {
                    char h = parser->text->data[parser->pos++];
                    int digit = (h >= '0' && h <= '9') ? h - '0'
                        : (h >= 'a' && h <= 'f') ? h - 'a' + 10
                        : (h >= 'A' && h <= 'F') ? h - 'A' + 10 : 0;
                    code = code * 16 + digit;
                }
                char utf8[3];
                int n = 0;
                if (code < 0x80) {
                    utf8[n++] = (char)code;
                } else if (code < 0x800) {
                    utf8[n++] = (char)(0xC0 | (code >> 6));
                    utf8[n++] = (char)(0x80 | (code & 0x3F));
                } else {
                    utf8[n++] = (char)(0xE0 | (code >> 12));
                    utf8[n++] = (char)(0x80 | ((code >> 6) & 0x3F));
                    utf8[n++] = (char)(0x80 | (code & 0x3F));
                }
                result = k_str_concat(result, k_str_bytes(utf8, (size_t)n));
            } else {
                result = k_str_concat(result, k_str_bytes(&esc, 1));
            }
        } else {
            result = k_str_concat(result, k_str_bytes(&c, 1));
        }
    }
    k_raise("ValueError", "json: unterminated string");
    return result;
}

static KValue k_json_parse_number(KJsonParser *parser) {
    int64_t start = parser->pos;
    bool floating = false;
    if (parser->text->data[parser->pos] == '-') ++parser->pos;
    while (parser->pos < parser->text->len) {
        char c = parser->text->data[parser->pos];
        if (c >= '0' && c <= '9') { ++parser->pos; continue; }
        if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
            if (c == '.' || c == 'e' || c == 'E') floating = true;
            ++parser->pos;
            continue;
        }
        break;
    }
    KStr *slice = k_str_bytes(parser->text->data + start, (size_t)(parser->pos - start));
    return floating ? k_from_double(k_str_to_double(slice)) : k_from_int64(k_str_to_int(slice));
}

static KValue k_json_parse_value(KJsonParser *parser) {
    k_json_skip(parser);
    if (parser->pos >= parser->text->len) {
        k_raise("ValueError", "json: unexpected end of input");
        return k_none();
    }
    char c = parser->text->data[parser->pos];
    if (c == '"') return k_from_str(k_json_parse_string(parser));
    if (c == '[') {
        ++parser->pos;
        KList *list = k_list_new();
        k_json_skip(parser);
        if (parser->pos < parser->text->len && parser->text->data[parser->pos] == ']') {
            ++parser->pos;
            return k_from_list(list);
        }
        for (;;) {
            k_list_append(list, k_json_parse_value(parser));
            if (k_exc_active) return k_none();
            k_json_skip(parser);
            if (parser->pos >= parser->text->len) break;
            char sep = parser->text->data[parser->pos++];
            if (sep == ']') break;
            if (sep != ',') { k_raise("ValueError", "json: expected ',' or ']'"); return k_none(); }
        }
        return k_from_list(list);
    }
    if (c == '{') {
        ++parser->pos;
        KDict *dict = k_dict_new();
        k_json_skip(parser);
        if (parser->pos < parser->text->len && parser->text->data[parser->pos] == '}') {
            ++parser->pos;
            return k_from_dict(dict);
        }
        for (;;) {
            k_json_skip(parser);
            KStr *key = k_json_parse_string(parser);
            if (k_exc_active) return k_none();
            k_json_skip(parser);
            if (parser->pos >= parser->text->len || parser->text->data[parser->pos] != ':') {
                k_raise("ValueError", "json: expected ':'");
                return k_none();
            }
            ++parser->pos;
            k_dict_set(dict, k_from_str(key), k_json_parse_value(parser));
            if (k_exc_active) return k_none();
            k_json_skip(parser);
            if (parser->pos >= parser->text->len) break;
            char sep = parser->text->data[parser->pos++];
            if (sep == '}') break;
            if (sep != ',') { k_raise("ValueError", "json: expected ',' or '}'"); return k_none(); }
        }
        return k_from_dict(dict);
    }
    if (c == 't' && parser->pos + 4 <= parser->text->len
        && k_memcmp(parser->text->data + parser->pos, "true", 4) == 0) {
        parser->pos += 4;
        return k_from_bool(true);
    }
    if (c == 'f' && parser->pos + 5 <= parser->text->len
        && k_memcmp(parser->text->data + parser->pos, "false", 5) == 0) {
        parser->pos += 5;
        return k_from_bool(false);
    }
    if (c == 'n' && parser->pos + 4 <= parser->text->len
        && k_memcmp(parser->text->data + parser->pos, "null", 4) == 0) {
        parser->pos += 4;
        return k_none();
    }
    return k_json_parse_number(parser);
}

KValue k_json_loads(KStr *text) {
    KJsonParser parser;
    parser.text = text;
    parser.pos = 0;
    KValue value = k_json_parse_value(&parser);
    if (k_exc_active) return k_none();
    k_json_skip(&parser);
    if (parser.pos != text->len) {
        k_raise("ValueError", "json: trailing data");
        return k_none();
    }
    return value;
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
