CXX = g++
AR = ar
CPPFLAGS += -Iinclude
CXXFLAGS ?= -std=c++17 -Wall -Wextra -Wpedantic -O2
SOURCES = linear_algebra_lib.cpp matrix_advanced.cpp matrix_operations.cpp \
          vector_geometry.cpp advanced_algorithms.cpp solvers.cpp eigen.cpp optimization.cpp
OBJECTS = $(SOURCES:%.cpp=build/%.o)

ifeq ($(OS),Windows_NT)
SHELL := cmd.exe
EXE := .exe
CREATE_BUILD = if not exist build mkdir build
RUN_TESTS = .\build\linalg_tests.exe
else
EXE :=
CREATE_BUILD = mkdir -p build
RUN_TESTS = ./build/linalg_tests
endif

.PHONY: all test clean
all: build/liblinalg.a build/linear_algebra_demo$(EXE)

build:
	$(CREATE_BUILD)

build/%.o: %.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

build/liblinalg.a: $(OBJECTS)
	$(AR) rcs $@ $^

build/main.o: main.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

build/tests.o: tests/test_linalg.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

build/linear_algebra_demo$(EXE): build/main.o build/liblinalg.a
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

build/linalg_tests$(EXE): build/tests.o build/liblinalg.a
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

test: build/linalg_tests$(EXE)
	$(RUN_TESTS)

clean:
ifeq ($(OS),Windows_NT)
	powershell -NoProfile -Command "Remove-Item -Path build/*.o,build/*.d,build/*.a,build/*.exe -Force -ErrorAction SilentlyContinue; exit 0"
else
	rm -f $(OBJECTS) build/*.d build/main.o build/tests.o build/liblinalg.a build/linear_algebra_demo build/linalg_tests
endif

-include $(OBJECTS:.o=.d) build/main.d build/tests.d

