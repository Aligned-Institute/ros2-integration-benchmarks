CXX ?= clang++
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CXXFLAGS := -std=c++20 -O3 -fPIC -Wall -Wextra -Iinclude

# Enable native SIMD instruction set (AVX-512 / AVX2 on x86_64, NEON on arm64)
ifeq ($(UNAME_M),x86_64)
  CXXFLAGS += -march=native
endif

ifeq ($(UNAME_S),Darwin)
  SHLIB := build/libhdc_kernel.dylib
  SHFLAGS := -dynamiclib
else
  SHLIB := build/libhdc_kernel.so
  SHFLAGS := -shared
endif

BENCH := build/bench_kernel

.PHONY: all bench clean

all: $(SHLIB) $(BENCH)

build:
	mkdir -p build

$(SHLIB): src/hdc_kernel.cpp include/hdc_kernel.hpp | build
	$(CXX) $(CXXFLAGS) $(SHFLAGS) src/hdc_kernel.cpp -o $@

$(BENCH): tests/bench_kernel.cpp src/hdc_kernel.cpp include/hdc_kernel.hpp | build
	$(CXX) $(CXXFLAGS) tests/bench_kernel.cpp src/hdc_kernel.cpp -o $@

bench: $(BENCH)
	./$(BENCH)

clean:
	rm -rf build
