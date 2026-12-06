# Third-party notices

This repository is MIT licensed. See `LICENSE`.

The packages below are installed with Homebrew and used at build or run time. Their source is not vendored in this tree. Versions are the installed builds recorded in `docs/freeze-w5.txt` on 6 Dec 2026.

| Package | Version | License | Upstream |
|---|---|---|---|
| GLFW | 3.5.1 | Zlib | https://www.glfw.org/ |
| Vulkan-Headers | 1.4.357.0 | Apache-2.0 | https://github.com/KhronosGroup/Vulkan-Headers |
| Vulkan-Loader | 1.4.357.0 | Apache-2.0 | https://github.com/KhronosGroup/Vulkan-Loader |
| MoltenVK | 1.4.2 | Apache-2.0 | https://github.com/KhronosGroup/MoltenVK |
| glslang | 16.5.0 | Khronos | https://github.com/KhronosGroup/glslang |

GLFW opens the window and the Vulkan surface. Vulkan-Headers and Vulkan-Loader provide the Vulkan API and the ICD loader. MoltenVK is the Vulkan driver on Metal. glslang (`glslangValidator`) compiles GLSL to SPIR-V during the CMake build.
