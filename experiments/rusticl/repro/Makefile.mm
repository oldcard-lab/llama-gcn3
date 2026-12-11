rusticl_mm_repro: rusticl_mm_repro.c
	gcc -O2 -Wall -Wextra -std=c11 -o $@ $< -lOpenCL -lm
