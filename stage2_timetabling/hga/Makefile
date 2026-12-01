# Build the UAM Hybrid-GA scheduler (OpenMP, two nested levels).
#   make            -> builds ./uam_hybrid_ga
#   make clean
#
# Threads are set at run time:
#   OMP_NUM_THREADS  -> total number of threads
#   EPS_THREADS      -> threads over epsilon (default: number of epsilons, 11)
#   DECODE_THREADS   -> threads for population decoding (default: chosen by OpenMP)
#
# Example, 16 cores:
#   OMP_NUM_THREADS=16 EPS_THREADS=11 DECODE_THREADS=2 ./uam_hybrid_ga matrix.xlsx 20 20

CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -fopenmp
CC       ?= gcc
CFLAGS   ?= -O2

uam_hybrid_ga: uam_hybrid_ga.o miniz.o
	$(CXX) $(CXXFLAGS) $^ -o $@

uam_hybrid_ga.o: uam_hybrid_ga.cpp xlsx_io.h svg_chart.h miniz.h
	$(CXX) $(CXXFLAGS) -c uam_hybrid_ga.cpp -o $@

miniz.o: miniz.c miniz.h
	$(CC) $(CFLAGS) -c miniz.c -o $@

clean:
	rm -f uam_hybrid_ga uam_hybrid_ga.o miniz.o

.PHONY: clean
