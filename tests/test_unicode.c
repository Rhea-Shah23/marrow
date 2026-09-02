/* Checks the generated Unicode tables and the UTF-8 codec.
 *
 * The tables come out of tools/gen_unicode.py, so a test that reads them back
 * proves nothing about whether they are right. Two of the three checks here
 * are structural -- they catch bugs in the lookup rather than in the data --
 * and the third prints a digest to be compared against Python's own
 * unicodedata, which is the part that would catch a bad generator. */

#include "unicode.h"
#include "unicode_tables.h"

#include <stdio.h>
#include <string.h>

static int failures;

static void fail(const char *what, unsigned long a, unsigned long b)
{
    if (failures++ < 10)
        printf("\n  %s: %lu vs %lu", what, a, b);
}

/* Binary search against a linear scan of the same table. Catches an off-by-one
 * in the search without depending on the data being correct. */
static int linear(const cp_range *r, size_t n, uint32_t cp)
{
    for (size_t i = 0; i < n; i++)
        if (cp >= r[i].lo && cp <= r[i].hi)
            return 1;
    return 0;
}

static void check_search(void)
{
    for (uint32_t cp = 0; cp <= 0x10FFFF; cp++) {
        if (uni_is_letter(cp) != linear(uni_letter, UNI_LETTER_N, cp))
            fail("letter search", cp, 0);
        if (uni_is_number(cp) != linear(uni_number, UNI_NUMBER_N, cp))
            fail("number search", cp, 0);
        if (uni_is_space(cp) != linear(uni_space, UNI_SPACE_N, cp))
            fail("space search", cp, 0);
    }
}

/* Every legal codepoint must survive encode then decode unchanged, and report
 * the same length both ways. */
static void check_roundtrip(void)
{
    char buf[4];

    for (uint32_t cp = 0; cp <= 0x10FFFF; cp++) {
        size_t enc, dec;
        uint32_t back;

        if (cp >= 0xD800 && cp <= 0xDFFF)
            continue;               /* surrogates are not characters */

        enc  = utf8_encode(cp, buf);
        back = utf8_decode(buf, enc, &dec);
        if (back != cp)
            fail("roundtrip value", cp, back);
        if (dec != enc)
            fail("roundtrip length", enc, dec);
    }
}

/* Malformed input must yield U+FFFD and advance by exactly one byte, so a
 * caller stepping by the reported length cannot stall or overrun. */
static void check_malformed(void)
{
    static const struct { const char *in; size_t avail; } bad[] = {
        {"\x80",             1},   /* lone continuation byte */
        {"\xC2",             1},   /* truncated 2-byte lead */
        {"\xE0\xA0",         2},   /* truncated 3-byte lead */
        {"\xF0\x9F\x98",     3},   /* truncated 4-byte lead */
        {"\xC0\xAF",         2},   /* overlong encoding of '/' */
        {"\xE0\x80\xAF",     3},   /* overlong, three bytes */
        {"\xED\xA0\x80",     3},   /* UTF-8 encoded surrogate */
        {"\xF5\x80\x80\x80", 4},   /* beyond U+10FFFF */
        {"\xFF",             1},   /* never valid */
        {"\xC2\x41",         2},   /* lead followed by non-continuation */
    };

    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        size_t len;
        uint32_t cp = utf8_decode(bad[i].in, bad[i].avail, &len);

        if (cp != 0xFFFD)
            fail("malformed value", i, cp);
        if (len != 1)
            fail("malformed length", i, len);
    }
}

/* One number over the classification of every codepoint. Compared against the
 * same computation driven by Python's unicodedata, which shares no code with
 * the generated tables. */
static void print_digest(void)
{
    unsigned long long h = 0xcbf29ce484222325ull;

    for (uint32_t cp = 0; cp <= 0x10FFFF; cp++) {
        unsigned char bits = (unsigned char)(uni_is_letter(cp)
                                             | (uni_is_number(cp) << 1)
                                             | (uni_is_space(cp) << 2));
        h ^= bits;
        h *= 0x100000001b3ull;
    }
    printf("digest %016llx ", h);
}

int main(void)
{
    check_search();
    check_roundtrip();
    check_malformed();
    print_digest();

    if (failures) {
        printf("\n  %d failures\n", failures);
        return 1;
    }
    return 0;
}
