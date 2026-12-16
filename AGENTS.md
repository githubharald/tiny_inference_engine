# C++ and CMake Workflow
- Code is located in `src/`, tests in `tests/`
- Always `read` the corresponding `.h`/`.hpp` header before calling or editing a function
- Whenever you use `write` or `edit` on any source, header, or CMake file, verify the build using:
  `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release`
 and do not execute any potentially dangerous commands like `rm -rf`
- Only when asked run the tests using: `ctest --test-dir build --output-on-failure`
- Never finish a turn with compiler errors
- **FORBIDDEN:** NEVER invoke `g++`, `clang++`, `gcc`, `cc`, or `make` directly in `bash`, use CMake as shown above