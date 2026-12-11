CC      ?= gcc
CFLAGS  ?= -O2 -Wall -Wextra -std=c11
LDLIBS  ?= -lOpenCL

rusticl_repro: rusticl_repro.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f rusticl_repro

.PHONY: clean
