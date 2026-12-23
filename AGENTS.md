# C++ and CMake Workflow

- Code is located in `src/`, tests are in `tests/`
- Always `read` the corresponding `.h` header before calling or editing a function
- Whenever you use `write` or `edit` on any source, header, or CMake file, verify the build using:
  `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release`
- Only when asked run the tests using: `ctest --test-dir build --output-on-failure`
- Ask the user before doing changes with `write` or `edit`
- Added test functions need to be called from main() inside the test file
- Code comments start lowercase and end without a period
- Batches passed through the network have CxHxW shape (no batch dimension like usually!)
- Never finish a turn with compiler errors
- **FORBIDDEN:**
    - NEVER invoke `g++`, `clang++`, `gcc`, `cc`, or `make` directly in `bash`, use CMake as shown above
    - NEVER invoke potentially dangerous commands like `rm -rf`
    - DO NOT use git except if told so
