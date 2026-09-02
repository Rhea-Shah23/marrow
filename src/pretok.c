#include "pretok.h"
#include "unicode.h"

#include <string.h>

/* Llama 3's pre-tokenizer, which upstream writes as one regex:
 *
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)     contractions
 *   |[^\r\n\p{L}\p{N}]?\p{L}+        a word, with one optional leading mark
 *   |\p{N}{1,3}                      one to three digits
 *   | ?[^\s\p{L}\p{N}]+[\r\n]*       punctuation, with an optional leading space
 *   |\s*[\r\n]+                      a run of blank space ending in newlines
 *   |\s+(?!\S)                       trailing whitespace
 *   |\s+                             any whitespace
 *
 * Rather than carry a regex engine, each alternative is a function below and
 * they are tried in order -- alternation in these engines is first-match, not
 * longest-match, so order is the semantics and not an optimisation.
 *
 * Where an alternative could backtrack, it is noted why it does not need to.
 */

static uint32_t at(const char *s, size_t n, size_t i, size_t *len)
{
    return utf8_decode(s + i, n - i, len);
}

/* An optional leading mark is anything that is not a letter, a digit, or a
 * newline. Shared by the word rule. */
static int is_mark(uint32_t cp)
{
    return cp != '\r' && cp != '\n' && !uni_is_letter(cp) && !uni_is_number(cp);
}

static size_t match_contraction(const char *s, size_t n)
{
    static const char *const sfx[] = {"s", "t", "re", "ve", "m", "ll", "d"};

    if (n < 2 || s[0] != '\'')
        return 0;

    for (size_t i = 0; i < sizeof sfx / sizeof sfx[0]; i++) {
        size_t k = strlen(sfx[i]);
        size_t j;

        if (n < 1 + k)
            continue;
        for (j = 0; j < k; j++) {
            char c = s[1 + j];

            if (c >= 'A' && c <= 'Z')
                c = (char)(c - 'A' + 'a');      /* the group is (?i:) */
            if (c != sfx[i][j])
                break;
        }
        if (j == k)
            return 1 + k;
    }
    return 0;
}

static size_t match_word(const char *s, size_t n)
{
    size_t i = 0, len;
    uint32_t cp = at(s, n, 0, &len);

    if (is_mark(cp))
        i = len;

    /* One or more letters must follow. There is no backtracking to try the
     * empty prefix: the mark was taken only because it is not a letter, so
     * the alternative with no mark would fail at the same position. */
    size_t start = i;
    while (i < n) {
        cp = at(s, n, i, &len);
        if (!uni_is_letter(cp))
            break;
        i += len;
    }
    return i > start ? i : 0;
}

static size_t match_digits(const char *s, size_t n)
{
    size_t i = 0, len;

    for (int k = 0; k < 3 && i < n; k++) {
        uint32_t cp = at(s, n, i, &len);

        if (!uni_is_number(cp))
            break;
        i += len;
    }
    return i;
}

static size_t match_punct(const char *s, size_t n)
{
    size_t i = 0, len;

    /* A literal space, not general whitespace -- the pattern says ' ?'. */
    if (n > 0 && s[0] == ' ')
        i = 1;

    size_t start = i;
    while (i < n) {
        uint32_t cp = at(s, n, i, &len);

        if (uni_is_space(cp) || uni_is_letter(cp) || uni_is_number(cp))
            break;
        i += len;
    }
    if (i == start)
        return 0;           /* same reasoning as match_word: no retry helps */

    while (i < n && (s[i] == '\r' || s[i] == '\n'))
        i++;
    return i;
}

/* Length of the maximal run of whitespace at s.
 *
 * Also reports where the run's final codepoint begins, because backtracking
 * out of a whitespace match gives back a character and not a byte. */
static size_t space_run(const char *s, size_t n, size_t *last_start)
{
    size_t i = 0, len, start = 0;

    while (i < n) {
        uint32_t cp = at(s, n, i, &len);

        if (!uni_is_space(cp))
            break;
        start = i;
        i += len;
    }
    if (last_start)
        *last_start = start;
    return i;
}

static size_t match_blank_lines(const char *s, size_t n)
{
    size_t run = space_run(s, n, NULL), last = 0;

    /* '\s*[\r\n]+' with a greedy '\s*' consumes as much of the run as it can
     * while still leaving a newline for the second part to take, which lands
     * exactly one past the final newline in the run. */
    for (size_t i = 0; i < run; i++)
        if (s[i] == '\r' || s[i] == '\n')
            last = i + 1;
    return last;
}

static size_t match_trailing_space(const char *s, size_t n)
{
    size_t last, run = space_run(s, n, &last);

    if (run == 0)
        return 0;

    /* '\s+(?!\S)'. Greedy '\s+' takes the whole run, then the lookahead
     * rejects it when a non-space follows, and backtracking gives back one
     * character. That is what leaves a single space for the next chunk to
     * pick up as its leading mark, so " hello" stays one token.
     *
     * The character given back is one codepoint, not one byte. Subtracting a
     * byte splits multi-byte whitespace such as U+2003 down the middle and
     * feeds the decoder a bare continuation byte. */
    if (run == n)
        return run;                 /* end of input, nothing follows */
    return last;                    /* zero when the run is a single codepoint */
}

size_t pretok_next(const char *s, size_t n)
{
    size_t k;

    if (n == 0)
        return 0;

    if ((k = match_contraction(s, n)))   return k;
    if ((k = match_word(s, n)))          return k;
    if ((k = match_digits(s, n)))        return k;
    if ((k = match_punct(s, n)))         return k;
    if ((k = match_blank_lines(s, n)))   return k;
    if ((k = match_trailing_space(s, n))) return k;
    if ((k = space_run(s, n, NULL)))     return k;

    /* The alternatives above cover every character, so this is unreachable.
     * Advancing by one codepoint anyway keeps a caller's loop finite if that
     * ever stops being true. */
    utf8_decode(s, n, &k);
    return k;
}
