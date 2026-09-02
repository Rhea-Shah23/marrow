/* Pre-tokenizer split points, checked against HuggingFace.
 *
 * Expectations in this table were produced by running the reference
 * pre_tokenizer over each input and converting its character offsets to byte
 * lengths -- they are not hand-written, so they cannot quietly encode the same
 * misunderstanding the implementation might have.
 *
 * These are the cases worth failing loudly during a build. The exhaustive
 * check lives in tools/compare_pretok.py, which diffs a large random corpus
 * against the reference and needs Python, so it is not part of make test.
 *
 * Passing a file path splits that file instead, one NUL-separated record per
 * line of output, which is what the corpus tool consumes.
 */

#include "pretok.h"

#include <stdio.h>
#include <string.h>

static int failures;

static const struct {
    const char *name;
    const char *in;
    size_t      lens[24];
} cases[] = {
    {"plain words",         "hello world",                 {5, 6, 0}},
    {"leading spaces",      "  hello",                     {1, 6, 0}},
    {"contraction",         "don't",                       {3, 2, 0}},
    {"contraction upper",   "DON'T",                       {3, 2, 0}},
    {"two contractions",    "it's Bob's",                  {2, 2, 4, 2, 0}},
    {"letters and digits",  "abc123def",                   {3, 3, 3, 0}},
    {"five digits",         "12345",                       {3, 2, 0}},
    {"four digits",         "1234",                        {3, 1, 0}},
    {"blank line",          "a\n\nb",                      {1, 2, 1, 0}},
    {"spaces then newlines", "  \n\n  ",                    {4, 2, 0}},
    {"trailing spaces",     "trailing   ",                 {8, 3, 0}},
    {"leading punctuation", "!!!hello",                    {3, 5, 0}},
    {"spaced punctuation",  " !!! ",                       {4, 1, 0}},
    {"accented latin",      "h\xc3""\xa9""llo w\xc3""\xb6""rld", {6, 7, 0}},
    {"japanese",            "\xe6""\x97""\xa5""\xe6""\x9c""\xac""\xe8""\xaa""\x9e""\xe3""\x83""\x86""\xe3""\x82""\xad""\xe3""\x82""\xb9""\xe3""\x83""\x88""", {21, 0}},
    {"accent contraction",  "caf\xc3""\xa9""'s",           {5, 2, 0}},
    {"emoji",               "emoji \xf0""\x9f""\x99""\x82"" here", {5, 5, 5, 0}},
    {"tab",                 "tabs\there",                  {4, 5, 0}},
    {"crlf pair",           "\r\n\r\n",                    {4, 0}},
    {"double space",        "a  b",                        {1, 1, 2, 0}},
    {"single space",        " ",                           {1, 0}},
    {"single newline",      "\n",                          {1, 0}},
    {"contraction after x", "x'll y've",                   {1, 3, 2, 3, 0}},
    {"digits then letters", "007bond",                     {3, 4, 0}},
    {"mixed script",        "abc\xe4""\xb8""\xad""\xe6""\x96""\x87""def", {12, 0}},
    {"nbsp",                "a\xc2""\xa0""b",              {1, 3, 0}},
};

/* Splits each NUL-separated record in a file, printing the chunk lengths for
 * one record per line. Records are kept separate rather than concatenated
 * because some rules depend on where the input ends. */
static int split_file(const char *path)
{
    static char buf[1 << 22];
    FILE *fp = fopen(path, "rb");
    size_t n, pos = 0;

    if (!fp) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    n = fread(buf, 1, sizeof buf, fp);
    fclose(fp);

    while (pos < n) {
        size_t end = pos;
        size_t off = 0;

        while (end < n && buf[end] != '\0')
            end++;

        while (off < end - pos) {
            size_t got = pretok_next(buf + pos + off, end - pos - off);
            printf("%zu%s", got, off + got < end - pos ? " " : "");
            off += got;
        }
        printf("\n");
        pos = end + 1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2)
        return split_file(argv[1]);

    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        const char *s = cases[c].in;
        size_t n = strlen(s), off = 0;
        int i = 0;

        while (off < n) {
            size_t got = pretok_next(s + off, n - off);
            size_t want = cases[c].lens[i];

            if (got != want) {
                printf("\n  %s: chunk %d is %zu bytes, expected %zu",
                       cases[c].name, i, got, want);
                failures++;
                break;
            }
            off += got;
            i++;
        }
        if (off == n && cases[c].lens[i] != 0) {
            printf("\n  %s: stopped after %d chunks, expected more",
                   cases[c].name, i);
            failures++;
        }
    }

    if (failures) {
        printf("\n  %d failures\n", failures);
        return 1;
    }
    printf("%zu cases ", sizeof cases / sizeof cases[0]);
    return 0;
}
