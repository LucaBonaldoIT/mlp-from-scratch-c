CC      ?= cc
CFLAGS  ?= -std=c11 -Wall -Wextra -Wpedantic -O2 -g
LDLIBS  := -lm
INC     := -Iinclude

BUILD   := build
SRC     := $(filter-out src/main.c,$(wildcard src/*.c))
OBJ     := $(SRC:src/%.c=$(BUILD)/%.o)
TESTS   := $(wildcard tests/*.c)
TESTBIN := $(TESTS:tests/%.c=$(BUILD)/%)

.PHONY: all run test clean

all: $(BUILD)/mlp

$(BUILD)/mlp: $(OBJ) $(BUILD)/main.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) -c $< -o $@

$(BUILD)/test_%: tests/test_%.c $(OBJ) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) $^ -o $@ $(LDLIBS)

$(BUILD):
	mkdir -p $@

run: $(BUILD)/mlp
	./$(BUILD)/mlp

test: $(TESTBIN)
	@for t in $(TESTBIN); do echo "== $$t"; ./$$t || exit 1; done

clean:
	rm -rf $(BUILD)
