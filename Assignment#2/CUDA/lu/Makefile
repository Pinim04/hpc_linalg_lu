ifndef CUDA_HOME
CUDA_HOME := /usr/local/cuda
endif

ifndef EXERCISE
EXERCISE := lu.cu
endif

UTIL_DIR  ?= ../utilities
BUILD_DIR ?= ./build

NVCC := $(CUDA_HOME)/bin/nvcc
CXX  := g++

OPT   := -O2 -g
# GPU architecture: sm_89 = RTX 4070 (laptop, CUDA 13), sm_53 = Jetson Nano (CUDA 10.2).
# Override with `make ARCH=sm_53`. cuda_benchmark.sh exports ARCH=sm_53 unless ARCH is already set.
ARCH  ?= sm_89
NVOPT := -arch=$(ARCH) -Xcompiler -fopenmp -lineinfo --ptxas-options=-v

CFLAGS    := $(OPT) -I. -I$(UTIL_DIR) $(EXT_CFLAGS) $(EXT_CXXFLAGS)
CXXFLAGS  := $(CFLAGS)
LDFLAGS   := -lm -lcudart $(EXT_LDFLAGS)

NVCFLAGS  := $(CXXFLAGS) $(NVOPT)
NVLDFLAGS := $(LDFLAGS) -lgomp

# The library-based LU (lu_lib.cu) needs cuBLAS (trsm, gemm) and cuSOLVER (getrf).
ifeq ($(EXERCISE),lu_lib.cu)
NVLDFLAGS += -lcublas -lcusolver
endif

OBJS := $(BUILD_DIR)/polybench.c.o $(EXERCISE:%=$(BUILD_DIR)/%.o)
EXE  := $(EXERCISE:.cu=.exe)

$(EXE): $(OBJS)
	$(MKDIR_P) $(dir $@)
	$(NVCC) $(NVCFLAGS) $(OBJS) -o $@ $(NVLDFLAGS)

$(BUILD_DIR)/polybench.c.o: $(UTIL_DIR)/polybench.c
	$(MKDIR_P) $(dir $@)
	$(CXX) $(CFLAGS) -Dnew=pb_new -c $< -o $@

$(BUILD_DIR)/%.cu.o: %.cu
	$(MKDIR_P) $(dir $@)
	$(NVCC) $(NVCFLAGS) -c $< -o $@

$(BUILD_DIR)/%.cpp.o: %.cpp
	$(MKDIR_P) $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.c.o: %.c
	$(MKDIR_P) $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@
all: $(EXE)

.PHONY: run profile metrics clean selftest

# Host-only self-test of the correctness check in lu_verify.h (no GPU needed).
selftest:
	$(CXX) -O2 -I. -DLU_VERIFY test_lu_verify.cpp -o test_lu_verify.exe -lm
	./test_lu_verify.exe
run: $(EXE)
	./$(EXE)

profile: $(EXE)
	sudo $(CUDA_HOME)/bin/nvprof --unified-memory-profiling off --profile-from-start off ./$(EXE)

metrics: $(EXE)
	sudo $(CUDA_HOME)/bin/nvprof --unified-memory-profiling off --profile-from-start off --print-gpu-trace --metrics "eligible_warps_per_cycle,achieved_occupancy,sm_efficiency,ipc" ./$(EXE)

clean:
	-rm -fr $(BUILD_DIR) *.exe *.out *~

MKDIR_P ?= mkdir -p