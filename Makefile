CXX = g++
CXXFLAGS = -std=c++17 -Wall -O2

SOURCES = linear_algebra_lib.cpp \
          matrix_advanced.cpp \
          matrix_operations.cpp \
          vector_geometry.cpp \
          advanced_algorithms.cpp \
          main.cpp

OBJECTS = $(SOURCES:.cpp=.o)
TARGET = linear_algebra_demo

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) -o $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJECTS) $(TARGET)

