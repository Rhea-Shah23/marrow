CC      := clang
CFLAGS  := -std=c11 -O3 -mcpu=native -Wall -Wextra -Wpedantic -Wshadow -MMD -MP
LDFLAGS :=

SRC := $(wildcard src/*.c)
OBJ := $(SRC:src/%.c=build/%.o)
DEP := $(OBJ:.o=.d)
BIN := build/marrow

.PHONY: all clean
all: $(BIN)

$(BIN): $(OBJ)
	$(CC) $(LDFLAGS) -o $@ $^

build/%.o: src/%.c | build
	$(CC) $(CFLAGS) -c -o $@ $<

build:
	@mkdir -p build

clean:
	rm -rf build

-include $(DEP)
