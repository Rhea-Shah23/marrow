#include "unicode.h"
#include "unicode_tables.h"

static int in_ranges(const cp_range *r, size_t n, uint32_t cp)
{
    size_t lo = 0, hi = n;

    /* The tables are sorted and disjoint, so this is a plain binary search
     * over about 660 entries at worst -- ten comparisons. */
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;

        if (cp < r[mid].lo)
            hi = mid;
        else if (cp > r[mid].hi)
            lo = mid + 1;
        else
            return 1;
    }
    return 0;
}

int uni_is_letter(uint32_t cp) { return in_ranges(uni_letter, UNI_LETTER_N, cp); }
int uni_is_number(uint32_t cp) { return in_ranges(uni_number, UNI_NUMBER_N, cp); }
int uni_is_space(uint32_t cp)  { return in_ranges(uni_space,  UNI_SPACE_N,  cp); }

uint32_t utf8_decode(const char *s, size_t avail, size_t *len)
{
    const uint8_t *p = (const uint8_t *)s;
    uint32_t cp;
    size_t n;

    *len = 1;
    if (p[0] < 0x80)
        return p[0];

    if ((p[0] & 0xE0) == 0xC0)      { n = 2; cp = p[0] & 0x1Fu; }
    else if ((p[0] & 0xF0) == 0xE0) { n = 3; cp = p[0] & 0x0Fu; }
    else if ((p[0] & 0xF8) == 0xF0) { n = 4; cp = p[0] & 0x07u; }
    else return 0xFFFD;             /* continuation byte or invalid lead */

    if (n > avail)
        return 0xFFFD;

    for (size_t i = 1; i < n; i++) {
        if ((p[i] & 0xC0) != 0x80)
            return 0xFFFD;          /* truncated sequence */
        cp = (cp << 6) | (p[i] & 0x3Fu);
    }

    /* Reject overlong encodings, surrogates, and anything past the maximum.
     * All three decode to a plausible-looking number and none of them is a
     * legal character, so accepting them would let malformed input masquerade
     * as valid text. */
    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
        return 0xFFFD;
    if ((n == 2 && cp < 0x80) || (n == 3 && cp < 0x800) || (n == 4 && cp < 0x10000))
        return 0xFFFD;

    *len = n;
    return cp;
}

size_t utf8_encode(uint32_t cp, char *buf)
{
    if (cp < 0x80) {
        buf[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800) {
        buf[0] = (char)(0xC0 | (cp >> 6));
        buf[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        buf[0] = (char)(0xE0 | (cp >> 12));
        buf[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        buf[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    buf[0] = (char)(0xF0 | (cp >> 18));
    buf[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    buf[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    buf[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}
