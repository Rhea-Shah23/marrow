CC      := clang
CFLAGS  := -std=c11 -O3 -mcpu=native -Wall -Wextra -Wpedantic -Wshadow -MMD -MP -Isrc
LDFLAGS :=

# Everything except main.c is shared with the tests.
LIB_SRC := $(filter-out src/main.c, $(wildcard src/*.c src/jit/*.c))
LIB_OBJ := $(LIB_SRC:src/%.c=build/%.o)
BIN     := build/marrow

TEST_SRC := $(wildcard tests/*.c)
TEST_BIN := $(TEST_SRC:tests/%.c=build/%)

BENCH_SRC := $(wildcard bench/*.c)
BENCH_BIN := $(BENCH_SRC:bench/%.c=build/%)

DEP := $(LIB_OBJ:.o=.d) build/main.d $(TEST_BIN:%=%.d) $(BENCH_BIN:%=%.d)

.PHONY: all test bench clean
all: $(BIN)

$(BIN): $(LIB_OBJ) build/main.o
	$(CC) $(LDFLAGS) -o $@ $(filter %.o,$^)
	@$(SIGN)

build/%.o: src/%.c | build
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

# Anything that can run generated code needs the allow-jit entitlement. Ad-hoc
# signing (-s -) is enough on a development machine; no certificate involved.
SIGN = codesign -s - -f --entitlements jit.entitlements $@ 2>/dev/null

$(BIN): jit.entitlements

build/%: tests/%.c $(LIB_OBJ) | build
	$(CC) $(CFLAGS) -o $@ $< $(LIB_OBJ) $(LDFLAGS)
	@$(SIGN)

build/%: bench/%.c $(LIB_OBJ) | build
	$(CC) $(CFLAGS) -o $@ $< $(LIB_OBJ) $(LDFLAGS)
	@$(SIGN)

bench: $(BENCH_BIN)
	@./bench/run.sh quick

test: $(TEST_BIN)
	@fail=0; for t in $(TEST_BIN); do \
	    printf '%-28s ' "$$(basename $$t)"; \
	    if $$t; then echo "ok"; else echo "FAILED"; fail=1; fi; \
	done; exit $$fail

build:
	@mkdir -p build

clean:
	rm -rf build

-include $(DEP)
