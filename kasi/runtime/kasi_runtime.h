/* KASI runtime: native scalars plus a tagged dynamic fallback.
   Deliberately libc-free so Zig's build-exe can link it without a CRT. */
#ifndef KASI_RUNTIME_H
#define KASI_RUNTIME_H

#include <stdbool.h>
#include <stdint.h>

/* Symbols exported by --emit-lib; harmless for standalone executables. */
#if defined(_WIN32)
#define KASI_EXPORT __declspec(dllexport)
#else
#define KASI_EXPORT __attribute__((visibility("default")))
#endif

/* No libc headers: define size_t from the compiler's own sizeof type. */
typedef __typeof__(sizeof(0)) size_t;

typedef enum {
    K_INT = 0,
    K_FLOAT,
    K_BOOL,
    K_STR,
    K_LIST,
    K_DICT,
    K_OBJ,
    K_MODULE,
    K_FUNC,
    K_GEN,
    K_NONE
} KType;

typedef struct KStr KStr;
typedef struct KList KList;
typedef struct KDict KDict;
typedef struct KObject KObject;
typedef struct KFunction KFunction;
typedef struct KGenerator KGenerator;

typedef struct {
    KType tag;
    union {
        int64_t i;
        double f;
        bool b;
        KStr *s;
        KList *l;
        KDict *d;
        KObject *o;
        KStr *module;
        KFunction *func;
        KGenerator *gen;
    } as;
} KValue;

/* Methods and function values receive boxed arguments plus keyword args. */
typedef KValue (*KMethodEx)(KValue self, int argc, KValue *argv, KDict *kwargs);
typedef KMethodEx KFuncEx;
typedef KValue (*KGenFn)(KGenerator *generator);

struct KStr {
    int64_t len;
    char *data;
};

struct KList {
    KValue *items;
    int64_t len;
    int64_t cap;
};

typedef struct {
    KValue key;
    KValue value;
    bool used;
    bool deleted;
} KEntry;

struct KDict {
    KEntry *entries;
    int64_t len;
    int64_t cap;
    KList *order;
};

struct KObject {
    KStr *class_name;
    KDict *fields;
    bool is_super;
    KValue super_self;
};

struct KFunction {
    KFuncEx fn;
    KValue closure;
    KStr *name;
    bool is_bound;
    KValue object;
    KStr *method;
};

/* Generators and coroutines: state -1 means exhausted. Locals are boxed so a
   generated resume function can suspend and continue without a C stack. */
struct KGenerator {
    KGenFn fn;
    int64_t state;
    int64_t index;
    KValue source;
    KValue value;
    KValue result;
    KDict *locals;
};

/* platform / process */
void k_write(const char *data, int64_t len);
void k_exit(int code);
void __main(void);

/* Conservative multicore support. A work function receives an inclusive-free
   [begin, end) slice and returns its partial reduction. The runtime splits the
   range across cores only on hosts with native thread support; everything else
   runs the work function once, so generated code stays portable. */
typedef int64_t (*KParallelI64Fn)(int64_t begin, int64_t end);
int64_t k_parallel_for_i64(int64_t begin, int64_t end, KParallelI64Fn fn);

/* ------------------------------------------------ exceptions / unwinding */

typedef struct {
    const char *type;
    const char *message;
    KValue value;
} KException;

extern KException k_exception;
extern bool k_exc_active;

/* k_fail raises a catchable RuntimeError; it no longer aborts the process. */
void k_fail(const char *message);
void k_raise(const char *type, const char *message);
void k_raise_value(const char *type, KValue value);
void k_clear_exception(void);
void k_restore_exception(KException exception);
bool k_exc_matches(const char *type);
KValue k_exc_value(void);
KValue k_exc_type_value(void);
void k_check_uncaught(void);

/* context-manager protocol used by with-statements */
bool k_has_method(KValue object, const char *name);
KValue k_with_enter(KValue manager);
bool k_with_exit(KValue manager, KValue exc_type, KValue exc_value);

/* forward declarations used by the inline helpers below */
KStr *k_to_str(KValue v);
int64_t k_str_to_int(KStr *s);
double k_str_to_double(KStr *s);

/* Boxing / unboxing lives in the header on purpose. Generated C is a separate
   translation unit from the runtime, and LTO needs LLVM extensions we do not
   have, so these small but very frequent helpers must be visible to inlining.
   When a typed value is boxed then immediately unboxed, the whole pair folds
   away. Error branches call the shared k_fail. */
static inline KValue k_none(void) {
    KValue v; v.tag = K_NONE; v.as.i = 0; return v;
}
static inline KValue k_from_int64(int64_t x) {
    KValue v; v.tag = K_INT; v.as.i = x; return v;
}
static inline KValue k_from_double(double x) {
    KValue v; v.tag = K_FLOAT; v.as.f = x; return v;
}
static inline KValue k_from_bool(bool x) {
    KValue v; v.tag = K_BOOL; v.as.b = x; return v;
}
static inline KValue k_from_str(KStr *x) {
    KValue v; v.tag = K_STR; v.as.s = x; return v;
}
static inline KValue k_from_list(KList *x) {
    KValue v; v.tag = K_LIST; v.as.l = x; return v;
}
static inline KValue k_from_dict(KDict *x) {
    KValue v; v.tag = K_DICT; v.as.d = x; return v;
}
static inline KValue k_from_generator(KGenerator *x) {
    KValue v; v.tag = K_GEN; v.as.gen = x; return v;
}
static inline int64_t k_as_int64(KValue v) {
    switch (v.tag) {
        case K_INT: return v.as.i;
        case K_FLOAT: return (int64_t)v.as.f;
        case K_BOOL: return v.as.b ? 1 : 0;
        case K_STR: return k_str_to_int(v.as.s);
        default: k_fail("cannot convert value to int"); return 0;
    }
}
static inline double k_as_double(KValue v) {
    switch (v.tag) {
        case K_INT: return (double)v.as.i;
        case K_FLOAT: return v.as.f;
        case K_BOOL: return v.as.b ? 1.0 : 0.0;
        case K_STR: return k_str_to_double(v.as.s);
        default: k_fail("cannot convert value to float"); return 0.0;
    }
}
static inline bool k_truthy(KValue v) {
    switch (v.tag) {
        case K_INT: return v.as.i != 0;
        case K_FLOAT: return v.as.f != 0.0;
        case K_BOOL: return v.as.b;
        case K_STR: return v.as.s->len > 0;
        case K_LIST: return v.as.l->len > 0;
        case K_DICT: return v.as.d->len > 0;
        case K_OBJ: return true;
        case K_MODULE: return true;
        case K_FUNC: return true;
        case K_GEN: return true;
        case K_NONE: return false;
    }
    return false;
}
static inline bool k_as_bool(KValue v) { return k_truthy(v); }
static inline KStr *k_as_str(KValue v) {
    return v.tag == K_STR ? v.as.s : k_to_str(v);
}
static inline KList *k_as_list(KValue v) {
    if (v.tag == K_LIST) return v.as.l;
    k_fail("expected a list");
    return (KList *)0;
}
static inline KDict *k_as_dict(KValue v) {
    if (v.tag == K_DICT) return v.as.d;
    if (v.tag == K_OBJ) return v.as.o->fields;
    k_fail("expected a dict");
    return (KDict *)0;
}
static inline KValue k_select(bool cond, KValue a, KValue b) { return cond ? a : b; }

/* arithmetic */
KValue k_add(KValue a, KValue b);
KValue k_sub(KValue a, KValue b);
KValue k_mul(KValue a, KValue b);
KValue k_div(KValue a, KValue b);
KValue k_floordiv(KValue a, KValue b);
KValue k_mod(KValue a, KValue b);
KValue k_pow(KValue a, KValue b);
KValue k_neg(KValue a);
KValue k_pos(KValue a);
int64_t k_floor_div_i64(int64_t a, int64_t b);
int64_t k_mod_i64(int64_t a, int64_t b);
int64_t k_pow_i64(int64_t a, int64_t b);
double k_div_f64(double x, double y);
double k_floor_f64(double x);
double k_floor_div_f64(double x, double y);
double k_fmod_f64(double x, double y);
double k_pow_f64(double a, double b);

/* comparison */
KValue k_eq(KValue a, KValue b);
KValue k_ne(KValue a, KValue b);
KValue k_lt(KValue a, KValue b);
KValue k_le(KValue a, KValue b);
KValue k_gt(KValue a, KValue b);
KValue k_ge(KValue a, KValue b);
bool k_contains(KValue container, KValue item);

/* strings */
KStr *k_str_new(const char *text);
KStr *k_str_concat(KStr *a, KStr *b);
KStr *k_str_char(KStr *s, int64_t index);
static inline int64_t k_str_len(KStr *s) { return s->len; }
bool k_str_eq(KStr *a, KStr *b);
int k_str_cmp(KStr *a, KStr *b);
int64_t k_str_to_int(KStr *s);
double k_str_to_double(KStr *s);
KStr *k_to_str(KValue v);

/* lists */
KList *k_list_from(int n, ...);
KList *k_list_new(void);
void k_list_append(KList *list, KValue value);
void k_list_extend(KList *target, KList *source);
KValue k_list_get(KList *list, int64_t index);
void k_list_set(KList *list, int64_t index, KValue value);
static inline int64_t k_list_len(KList *list) { return list->len; }
KList *k_list_concat(KList *a, KList *b);
KList *k_range(int n, ...);
int64_t k_len_dyn(KValue v);
KList *k_iterable_list(KValue value);
void k_list_sort(KList *list, bool reverse);
void k_list_reverse(KList *list);
KValue k_list_pop(KList *list, int argc, KValue *argv);
void k_list_insert(KList *list, int64_t index, KValue value);
bool k_list_remove(KList *list, KValue value);
int64_t k_list_index(KList *list, KValue value);
int64_t k_list_count(KList *list, KValue value);

/* slicing */
KList *k_list_slice(KList *list, int64_t start, int64_t stop, int64_t step,
                    bool has_start, bool has_stop, bool has_step);
KStr *k_str_slice(KStr *string, int64_t start, int64_t stop, int64_t step,
                  bool has_start, bool has_stop, bool has_step);
KValue k_slice_dyn(KValue value, int64_t start, int64_t stop, int64_t step,
                   bool has_start, bool has_stop, bool has_step);
KValue k_getitem(KValue container, KValue index);

/* built-in methods */
KValue k_builtin_method(KValue self, const char *name, int argc, KValue *argv, KDict *kwargs);
KValue k_builtin_list_method(KList *list, const char *name, int argc, KValue *argv, KDict *kwargs);
KValue k_builtin_dict_method(KDict *dict, const char *name, int argc, KValue *argv, KDict *kwargs);
KValue k_builtin_str_method(KStr *string, const char *name, int argc, KValue *argv, KDict *kwargs);

/* builtin functions */
KValue k_abs(KValue value);
KValue k_builtin_min(int argc, KValue *argv);
KValue k_builtin_max(int argc, KValue *argv);
KValue k_builtin_sum(KValue iterable, KValue start);
int64_t k_sum_int_list(KList *list);
double k_sum_float_list(KList *list);
KValue k_builtin_sorted(KValue iterable, bool reverse);
KValue k_builtin_reversed(KValue iterable);
KValue k_builtin_enumerate(KValue iterable, int64_t start);
KValue k_builtin_zip(int argc, KValue *argv);
KValue k_builtin_any(KValue iterable, bool want_all);
KValue k_builtin_round(KValue value, int argc, KValue *argv);
KValue k_builtin_divmod(KValue a, KValue b);
KValue k_builtin_chr(int64_t code);
int64_t k_builtin_ord(KStr *string);
KValue k_builtin_repr(KValue value);
KValue k_builtin_map(KValue fn, KValue iterable);
KValue k_builtin_filter(KValue fn, KValue iterable);

/* native math module */
double k_math_fabs(double x);
double k_math_sqrt(double x);
double k_math_ceil(double x);
double k_math_trunc(double x);
double k_math_exp(double x);
double k_math_log(double x);
double k_math_log2(double x);
double k_math_log10(double x);
double k_math_sin(double x);
double k_math_cos(double x);
double k_math_tan(double x);
double k_math_atan(double x);
double k_math_atan2(double y, double x);
double k_math_asin(double x);
double k_math_acos(double x);
double k_math_hypot(double x, double y);
double k_math_degrees(double x);
double k_math_radians(double x);
double k_math_copysign(double x, double y);
bool k_math_isnan(double x);
bool k_math_isinf(double x);
bool k_math_isfinite(double x);
int64_t k_math_gcd(int64_t a, int64_t b);
int64_t k_math_lcm(int64_t a, int64_t b);
int64_t k_math_factorial(int64_t n);
int64_t k_math_isqrt(int64_t n);
int64_t k_math_comb(int64_t n, int64_t k);
int64_t k_math_perm(int64_t n, int64_t k);

/* native random module */
void k_random_seed(uint64_t seed);
double k_random_random(void);
int64_t k_random_randint(int64_t a, int64_t b);
int64_t k_random_randrange(int64_t start, int64_t stop, int64_t step);
KValue k_random_choice(KValue sequence);
void k_random_shuffle(KList *list);
double k_random_uniform(double a, double b);
double k_random_gauss(double mu, double sigma);

/* native json module */
KStr *k_json_dumps(KValue value);
KValue k_json_loads(KStr *text);

/* dictionaries */
KDict *k_dict_new(void);
KDict *k_dict_from(int n, ...);
KValue k_dict_get(KDict *dict, KValue key);
KValue k_dict_get_default(KDict *dict, KValue key, KValue fallback);
void k_dict_set(KDict *dict, KValue key, KValue value);
bool k_dict_contains(KDict *dict, KValue key);
bool k_dict_delete(KDict *dict, KValue key);
int64_t k_dict_len(KDict *dict);
KList *k_dict_keys(KDict *dict);
KList *k_dict_values(KDict *dict);
KDict *k_dict_copy(KDict *dict);
void k_dict_update(KDict *target, KDict *source);

/* objects, classes, methods and modules */
void k_register_class(const char *name, int base_count, ...);
bool k_is_subclass(const char *name, const char *base);
bool k_is_instance(KValue value, const char *name);
KList *k_class_mro(const char *name);
KValue k_super(KValue object, const char *class_name);
KValue k_object_new(const char *class_name);
KValue k_object_get_attr(KValue object, const char *name);
void k_object_set_attr(KValue object, const char *name, KValue value);
KValue k_attr(KValue value, const char *name);
KStr *k_object_class_name(KValue object);
void k_register_method(const char *class_name, const char *method_name, KMethodEx method);
KValue k_call_method_ex(KValue object, const char *name, int argc, KValue *argv, KDict *kwargs);
KValue k_call_method_list(KValue object, const char *name, KList *args, KDict *kwargs);
KValue k_call_method(KValue object, const char *name, int argc, KValue *argv);
KValue k_call_method_v(KValue object, const char *name, int argc, ...);

/* first-class functions and bound methods */
KValue k_function_new(KFuncEx fn, KValue closure, const char *name);
KValue k_bound_method(KValue object, const char *name);
KValue k_call_function_value(KValue fn, int argc, KValue *argv, KDict *kwargs);

/* generators, iterators and coroutine helpers */
KValue k_generator_new(KGenFn fn, KDict *locals);
KValue k_iter(KValue value);
KValue k_iter_next(KValue iterator);
KValue k_iter_next_or_none(KValue iterator);
KValue k_generator_result(KValue generator);
KValue k_coroutine_run(KValue coroutine);

static inline KValue k_arg(int argc, KValue *argv, int index) {
    if (index < 0 || index >= argc) return k_none();
    return argv[index];
}
KValue k_module_new(const char *name);
void k_module_set_attr(KValue module, const char *name, KValue value);
KValue k_module_attr(KValue module, const char *name);
void k_global_set(const char *name, KValue value);
KValue k_global_get(const char *name);

/* printing */
void k_print(KValue v);
void k_print_int(int64_t v);
void k_print_double(double v);
void k_print_bool(bool v);
void k_print_str(KStr *v);
void k_print_many(int n, ...);

void k_runtime_error(const char *message);

/* profile-guided AOT: observed argument tags from an instrumented run */
void k_profile_event(const char *function, int index, KValue value);

#endif /* KASI_RUNTIME_H */
