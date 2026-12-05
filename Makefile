CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  ?= -lm

xp_xenosort: xp_xenosort.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: run clean

run: xp_xenosort
	./xp_xenosort

clean:
	rm -f xp_xenosort xp_xenosort.exe
