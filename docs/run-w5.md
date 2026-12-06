# Run result to be reported in week 5.

date: 6 Dec 2026

1. 
Run:
```
sw_vers
sysctl -n machdep.cpu.brand_string
brew info molten-vk vulkan-loader vulkan-headers glslang glfw

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(brew --prefix)"
cmake --build build -j
ctest --test-dir build --output-on-failure

export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
./build/laplace-check
./build/helmholtz-check
./build/hybrid-check
./build/hybrid-check --scene example
./build/ablation-check
```

Result:
```
ProductName:		macOS
ProductVersion:		26.7.3
BuildVersion:		25G342
Apple M5
==> molten-vk ✔: stable 1.4.2 (bottled), HEAD
Implementation of the Vulkan graphics and compute API on top of Metal
https://github.com/KhronosGroup/MoltenVK
Installed (on request)
From: https://github.com/Homebrew/homebrew-core/blob/HEAD/Formula/m/molten-vk.rb
License: Apache-2.0
==> Installed Versions
molten-vk ✔ 1.4.2 (84 files, 86.8MB) [Linked]
==> Dependencies
Dependents: 1
==> Requirements
Build: Xcode >= 11.7 (on macOS) ✔
Required: macOS ✔
==> Options
--HEAD
	Install HEAD version
==> Analytics
install: 7,251 (30 days), 14,472 (90 days), 57,522 (365 days)
install-on-request: 1,194 (30 days), 2,893 (90 days), 18,447 (365 days)
build-error: 44 (30 days)

==> vulkan-loader ↑: 1.4.357.0 → stable 1.4.363.0 (bottled), HEAD
Vulkan ICD Loader
https://github.com/KhronosGroup/Vulkan-Loader
Installed (on request)
From: https://github.com/Homebrew/homebrew-core/blob/HEAD/Formula/v/vulkan-loader.rb
License: Apache-2.0
==> Installed Versions
vulkan-loader ↑ 1.4.357.0 → 1.4.363.0 (15 files, 1.3MB) [Linked]
==> Dependencies
Required (1): vulkan-headers ↑
Recursive Runtime (1): all installed ✔
Dependents: 2
==> Options
--HEAD
	Install HEAD version
==> Analytics
install: 10,537 (30 days), 29,750 (90 days), 108,564 (365 days)
install-on-request: 1,224 (30 days), 3,168 (90 days), 15,305 (365 days)
build-error: 8 (30 days)

==> vulkan-headers ↑: 1.4.357.0 → stable 1.4.363.0 (bottled), HEAD
Vulkan Header files and API registry
https://www.vulkan.org/
Installed (on request)
From: https://github.com/Homebrew/homebrew-core/blob/HEAD/Formula/v/vulkan-headers.rb
License: Apache-2.0
==> Installed Versions
vulkan-headers ↑ 1.4.357.0 → 1.4.363.0 (72 files, 41.6MB) [Linked]
==> Dependencies
Dependents: 4
==> Options
--HEAD
	Install HEAD version
==> Analytics
install: 10,981 (30 days), 31,632 (90 days), 108,957 (365 days)
install-on-request: 1,239 (30 days), 2,891 (90 days), 13,167 (365 days)
build-error: 1 (30 days)

==> glslang ↑: 16.5.0 → stable 16.7.0 (bottled), HEAD
OpenGL and OpenGL ES reference compiler for shading languages
https://www.khronos.org/opengles/sdk/Reference-Compiler/
Installed (on request)
From: https://github.com/Homebrew/homebrew-core/blob/HEAD/Formula/g/glslang.rb
License: BSD-3-Clause AND GPL-3.0-or-later AND MIT AND Apache-2.0
==> Installed Versions
glslang ↑ 16.5.0 → 16.7.0 (36 files, 3.2MB) [Linked]
==> Dependencies
Required (2): spirv-headers ↑, spirv-tools ↑
Recursive Runtime (2): all installed ✔
Dependents: 2
==> Options
--HEAD
	Install HEAD version
==> Analytics
install: 7,730 (30 days), 15,923 (90 days), 39,233 (365 days)
install-on-request: 7,075 (30 days), 14,385 (90 days), 33,196 (365 days)
build-error: 12 (30 days)

==> glfw ✔: stable 3.5.1 (bottled), HEAD
Multi-platform library for OpenGL applications
https://www.glfw.org/
Installed (on request)
From: https://github.com/Homebrew/homebrew-core/blob/HEAD/Formula/g/glfw.rb
License: Zlib
==> Installed Versions
glfw ✔ 3.5.1 (16 files, 853.8KB) [Linked]
==> Options
--HEAD
	Install HEAD version
==> Analytics
install: 1,181 (30 days), 8,455 (90 days), 47,973 (365 days)
install-on-request: 895 (30 days), 7,699 (90 days), 44,062 (365 days)
build-error: 1 (30 days)
-- The CXX compiler identification is AppleClang 21.0.0.21000101
-- Detecting CXX compiler ABI info
-- Detecting CXX compiler ABI info - done
-- Check for working CXX compiler: /usr/bin/c++ - skipped
-- Detecting CXX compile features
-- Detecting CXX compile features - done
-- Found Vulkan: /opt/homebrew/lib/libvulkan.dylib (found version "1.4.357") found components: glslangValidator missing components: glslc
-- Performing Test CMAKE_HAVE_LIBC_PTHREAD
-- Performing Test CMAKE_HAVE_LIBC_PTHREAD - Success
-- Found Threads: TRUE
-- Configuring done (0.5s)
-- Generating done (0.0s)
-- Build files have been written to: /Users/kimnattanan/Desktop/cg/term/test/helmholtz-wods/build
[  8%] SPIR-V pass_d.vert
[  8%] SPIR-V pass_a.comp
[  8%] SPIR-V fill.comp
[ 13%] SPIR-V pass_c.comp
[ 13%] Building CXX object CMakeFiles/hwods_core.dir/src/eval/laplace.cpp.o
[ 16%] Building CXX object CMakeFiles/hwods_core.dir/src/algo/pass_b.cpp.o
[ 25%] Building CXX object CMakeFiles/hwods_core.dir/src/algo/weight.cpp.o
[ 27%] Building CXX object CMakeFiles/hwods_core.dir/src/algo/tiles.cpp.o
[ 27%] Building CXX object CMakeFiles/hwods_core.dir/src/algo/walk_on_stars.cpp.o
[ 27%] Building CXX object CMakeFiles/hwods_core.dir/src/eval/fdm.cpp.o
[ 30%] Building CXX object CMakeFiles/hwods_core.dir/src/algo/pass_c.cpp.o
[ 36%] Building CXX object CMakeFiles/hwods_core.dir/src/algo/sdf.cpp.o
[ 36%] Building CXX object CMakeFiles/hwods_core.dir/src/eval/rmse.cpp.o
[ 38%] SPIR-V pass_d.frag
/Users/kimnattanan/Desktop/cg/term/test/helmholtz-wods/shaders/pass_d.frag
/Users/kimnattanan/Desktop/cg/term/test/helmholtz-wods/shaders/pass_c.comp
/Users/kimnattanan/Desktop/cg/term/test/helmholtz-wods/shaders/fill.comp
/Users/kimnattanan/Desktop/cg/term/test/helmholtz-wods/shaders/pass_d.vert
/Users/kimnattanan/Desktop/cg/term/test/helmholtz-wods/shaders/pass_a.comp
[ 38%] Built target shaders
[ 41%] Linking CXX static library libhwods_core.a
[ 41%] Built target hwods_core
[ 44%] Building CXX object CMakeFiles/pass-a-check.dir/scripts/pass_a_check.cpp.o
[ 47%] Building CXX object CMakeFiles/hwods_gpu.dir/src/gpu/vulkan_fill.cpp.o
[ 50%] Building CXX object CMakeFiles/helmholtz-check.dir/scripts/helmholtz_check.cpp.o
[ 52%] Building CXX object CMakeFiles/pass-b-check.dir/scripts/pass_b_check.cpp.o
[ 55%] Building CXX object CMakeFiles/ablation-check.dir/scripts/ablation_check.cpp.o
[ 61%] Building CXX object CMakeFiles/hwods_tests.dir/tests/algo_tests.cpp.o
[ 61%] Building CXX object CMakeFiles/laplace-check.dir/scripts/laplace_check.cpp.o
[ 63%] Building CXX object CMakeFiles/hwods_gpu.dir/src/gpu/vulkan_pass_a.cpp.o
[ 66%] Building CXX object CMakeFiles/hwods_gpu.dir/src/gpu/vulkan_pass_c.cpp.o
[ 69%] Building CXX object CMakeFiles/hwods_gpu.dir/src/gpu/submit_timer.cpp.o
[ 72%] Linking CXX executable laplace-check
[ 75%] Linking CXX executable pass-a-check
[ 77%] Linking CXX executable helmholtz-check
[ 77%] Built target laplace-check
[ 77%] Built target pass-a-check
[ 80%] Linking CXX executable pass-b-check
[ 80%] Built target helmholtz-check
[ 80%] Built target pass-b-check
[ 83%] Linking CXX executable hwods_tests
[ 83%] Built target hwods_tests
[ 86%] Linking CXX executable ablation-check
[ 86%] Built target ablation-check
[ 88%] Linking CXX static library libhwods_gpu.a
[ 88%] Built target hwods_gpu
[ 94%] Building CXX object CMakeFiles/helmholtz-wods.dir/src/main.cpp.o
[ 94%] Building CXX object CMakeFiles/hybrid-check.dir/scripts/hybrid_check.cpp.o
[ 97%] Linking CXX executable helmholtz-wods
[ 97%] Built target helmholtz-wods
[100%] Linking CXX executable hybrid-check
[100%] Built target hybrid-check
Test project /Users/kimnattanan/Desktop/cg/term/test/helmholtz-wods/build
    Start 1: algo_tests
1/1 Test #1: algo_tests .......................   Passed    0.52 sec

100% tests passed out of 1

Total Test time (real) =   0.52 sec
helmholtz-wods Laplace empty-tank check
  max |BC − analytical|     = 0
  relative RMSE (WoS vs u*) = 0.00636688  (4096 walks/pt, 32×32)
  tiles 8×8  shared-empty co-edges 112
OK: analytical Laplace identity holds; WoS estimate printed for W2 tuning
=== Helmholtz Walk on Stars vs FDM Check ===
Tank: 1x1, k=2
Grid: 32x32 (256 walks/point)
SDF nodes: 4

1. Solving 2D Helmholtz FDM reference... done.
2. Running CPU Walk on Stars estimator... done.

Results:
  Relative RMSE (WoS vs FDM)     = 0.15165
  Mean |dn u| / range(u)         = 8.19816
  Field range [min, max]         = [0.00979, 1.01632]
  Obstacle boundary sample pts   = 68
  Water evaluation grid cells    = 893 / 1024

OK: Week 2 evaluation check complete. Both RMSE and normal derivative recorded.
=== Hybrid Agreement Check (circle-box) ===
Tank: 1x1 | tiles: 4x4 | interface_slots: 24 | unique histogram_slots: 17 | field grid: 32x32
Params: k=2 alpha=1 eps=0.0001 max_steps=64 radius_cap=0.15 passA_walks=64 passC_walks=64 seed=1

pass-a 0.445 ms
pass-c 14.132 ms

--- Agreement Results ---
  GPU vs CPU Pass A histogram rel. RMSE = 0.00000  [PASS <= 1e-2]
  GPU vs CPU Pass C field rel. RMSE     = 0.00000  [PASS <= 1e-2]
  CPU Hybrid vs FDM rel. RMSE           = 0.07808 (926 water cells)
  Pass C water pixels (tile-capped)     = 950 / 950
  Mean |dn u| / range(u)                = 1.05426 (48 pts, FDM range [0.00957, 1.01452])

--- Solve & Timings ---
  Pass B solve: ok=true | N=24 | min_pivot=2.834e-01 | rel_residual=5.575e-08
  pass-a-cpu = 2.9717 ms  (mean steps=12.91)
  pass-b     = 0.0093 ms  (CPU fence)
  pass-c-cpu = 77.3593 ms  (mean steps=15.75)

OK: hybrid-check complete.
=== Hybrid Agreement Check (example) ===
Tank: 1x1 | tiles: 4x4 | interface_slots: 24 | unique histogram_slots: 22 | field grid: 32x32
Params: k=2 alpha=1 eps=0.0001 max_steps=64 radius_cap=0.15 passA_walks=64 passC_walks=64 seed=1

pass-a 0.826 ms
pass-c 19.097 ms

--- Agreement Results ---
  GPU vs CPU Pass A histogram rel. RMSE = 0.00000  [PASS <= 1e-2]
  GPU vs CPU Pass C field rel. RMSE     = 0.00000  [PASS <= 1e-2]
  CPU Hybrid vs FDM rel. RMSE           = 0.08496 (893 water cells)
  Pass C water pixels (tile-capped)     = 923 / 923
  Mean |dn u| / range(u)                = 1.07131 (44 pts, FDM range [0.00979, 1.01632])

--- Solve & Timings ---
  Pass B solve: ok=true | N=24 | min_pivot=2.339e-01 | rel_residual=6.849e-08
  pass-a-cpu = 4.1627 ms  (mean steps=13.75)
  pass-b     = 0.0070 ms  (CPU fence)
  pass-c-cpu = 136.4626 ms  (mean steps=17.24)

OK: hybrid-check complete.
=== Week 4 Ablation & 1.5x RMSE Gate (make_example_scene) ===
Scene: bitten circle (non-convex) + box + rounded box (4 SDF nodes)
Params: k=2 radius_cap=0.15 eps=0.0001 max_steps=64 field=32x32 equal_walks_per_pixel=32 seed=1

walks/bkt  tiles    N  uniq   min_pivot   hyb_RMSE   wos_RMSE   ratio   steps(A/C/WoS)
       64   4x4    24    22    2.34e-01    0.08586    0.19477    2.27x  13.75 / 17.23 / 36.02
      256   4x4    24    22    2.58e-01    0.08306    0.19477    2.35x  14.25 / 17.23 / 36.02
     1024   4x4    24    22    2.77e-01    0.07664    0.19477    2.54x  14.37 / 17.23 / 36.02
      256   8x8   112    55    1.37e-01    0.06073    0.19477    3.21x  11.65 / 12.95 / 36.02
      256  16x16  480   130    1.43e-01    0.07405    0.19477    2.63x  8.24 / 10.54 / 36.02

Wrote ablation CSV: build/ablation.csv

--- Boundary Zero-Neumann Check (256 walks/bucket, 4x4) ---
  Mean |dn u| / range(u) [bitten circle] = 0.95733 (20 pts)
  Mean |dn u| / range(u) [box]           = 1.04481 (32 pts)
  Mean |dn u| / range(u) [rounded box]   = 0.90880 (16 pts)
  Mean |dn u| / range(u) [combined]      = 0.98708 (FDM range [0.00979, 1.01632])

--- Gate (256 walks/bucket, 4x4, equal 32 walks/px) ---
  RMSE ratio (pure WoS / hybrid) = 2.345x  [PASS >= 1.5x]
```

2. 
Run:
```
export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
./build/helmholtz-wods --frames 3
./build/helmholtz-wods --res 1080 --walks-c 4 --frames 3
./build/helmholtz-wods --res 720 --walks-c 1 --frames 3
./build/helmholtz-wods --validate --frames 3
echo $?
```

Result:
```
helmholtz-wods — Walk on Decomposed Subdomains (C++)
Window: shared empty operator, Pass D phase. tiles 4x4, demo 0. [ ] Dirichlet, WASD moves the box, R resets.
Error plot: 3 buckets from ablation.csv
Pass D presenting field image; phase only from here
passes=A,B,C
pass-a 0.925 ms
pass-a-empty 0.204 ms
Pass B solved 24 interface values, residual 4.08938e-08
pass-b 0.015 ms (fence)
RenderDoc: capture the first presented frame (Pass A, then Pass C and Pass D)
pass-c 194.729 ms
Pass C field 720x720, present 720x720, nonzero 454210, center (0.056, 0.000)
  height near bitten circle 0.041
  height near box 0.024
  height near rounded box 0.159
pass-d 0.024 ms
helmholtz-wods — Walk on Decomposed Subdomains (C++)
Window: shared empty operator, Pass D phase. tiles 4x4, demo 0. [ ] Dirichlet, WASD moves the box, R resets.
Error plot: 3 buckets from ablation.csv
Pass D presenting field image; phase only from here
passes=A,B,C
pass-a 0.179 ms
pass-a-empty 0.031 ms
Pass B solved 24 interface values, residual 4.08938e-08
pass-b 0.008 ms (fence)
RenderDoc: capture the first presented frame (Pass A, then Pass C and Pass D)
pass-c 102.281 ms
Pass C field 1080x1080, present 1080x842, nonzero 975970, center (0.052, 0.000)
  height near bitten circle 0.036
  height near box 0.026
  height near rounded box 0.137
pass-d 0.246 ms
helmholtz-wods — Walk on Decomposed Subdomains (C++)
Window: shared empty operator, Pass D phase. tiles 4x4, demo 0. [ ] Dirichlet, WASD moves the box, R resets.
Error plot: 3 buckets from ablation.csv
Pass D presenting field image; phase only from here
passes=A,B,C
pass-a 0.179 ms
pass-a-empty 0.033 ms
Pass B solved 24 interface values, residual 4.08938e-08
pass-b 0.007 ms (fence)
RenderDoc: capture the first presented frame (Pass A, then Pass C and Pass D)
pass-c 11.392 ms
Pass C field 720x720, present 720x720, nonzero 379572, center (0.077, 0.000)
  height near bitten circle 0.011
  height near box 0.016
  height near rounded box 0.137
pass-d 0.023 ms
helmholtz-wods — Walk on Decomposed Subdomains (C++)
Window: shared empty operator, Pass D phase. tiles 4x4, demo 0. [ ] Dirichlet, WASD moves the box, R resets.
validation INFO Loader Message vkCreateInstance: applicationName: "helmholtz-wods", applicationVersion: 4096, engineName: "helmholtz-wods", engineVersion: 4096, apiVersion: 1.2.0
validation INFO Loader Message vkCreateInstance: Requested 1 instance layer(s):
validation INFO Loader Message    VK_LAYER_KHRONOS_validation
validation INFO Loader Message vkCreateInstance: Requested 5 instance extension(s):
validation INFO Loader Message    VK_KHR_surface
validation INFO Loader Message    VK_EXT_metal_surface
validation INFO Loader Message    VK_KHR_portability_enumeration
validation INFO Loader Message    VK_KHR_get_physical_device_properties2
validation INFO Loader Message    VK_EXT_debug_utils
validation INFO Loader Message No valid vk_loader_settings.json file found, no loader settings will be active
validation INFO Loader Message Portability enumeration bit was set, enumerating portability drivers.
validation INFO Loader Message Searching for implicit layer manifest files
validation INFO Loader Message    In following locations:
validation INFO Loader Message       /Users/kimnattanan/Desktop/cg/term/test/helmholtz-wods/build/vulkan/implicit_layer.d
validation INFO Loader Message       /Users/kimnattanan/.config/vulkan/implicit_layer.d
validation INFO Loader Message       /opt/homebrew/etc/xdg/vulkan/implicit_layer.d
validation INFO Loader Message       /etc/xdg/vulkan/implicit_layer.d
validation INFO Loader Message       /opt/homebrew/etc/vulkan/implicit_layer.d
validation INFO Loader Message       /etc/vulkan/implicit_layer.d
validation INFO Loader Message       /Users/kimnattanan/.local/share/vulkan/implicit_layer.d
validation INFO Loader Message       /opt/homebrew/share/vulkan/implicit_layer.d
validation INFO Loader Message       /usr/local/share/vulkan/implicit_layer.d
validation INFO Loader Message       /usr/share/vulkan/implicit_layer.d
validation INFO Loader Message    Found no files
validation INFO Loader Message Searching for explicit layer manifest files
validation INFO Loader Message    In following locations:
validation INFO Loader Message       /Users/kimnattanan/Desktop/cg/term/test/helmholtz-wods/build/vulkan/explicit_layer.d
validation INFO Loader Message       /Users/kimnattanan/.config/vulkan/explicit_layer.d
validation INFO Loader Message       /opt/homebrew/etc/xdg/vulkan/explicit_layer.d
validation INFO Loader Message       /etc/xdg/vulkan/explicit_layer.d
validation INFO Loader Message       /opt/homebrew/etc/vulkan/explicit_layer.d
validation INFO Loader Message       /etc/vulkan/explicit_layer.d
validation INFO Loader Message       /Users/kimnattanan/.local/share/vulkan/explicit_layer.d
validation INFO Loader Message       /opt/homebrew/share/vulkan/explicit_layer.d
validation INFO Loader Message       /usr/local/share/vulkan/explicit_layer.d
validation INFO Loader Message       /usr/share/vulkan/explicit_layer.d
validation INFO Loader Message    Found the following files:
validation INFO Loader Message       /opt/homebrew/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json
validation INFO Loader Message Found manifest file /opt/homebrew/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json (file version 1.2.0)
validation INFO Loader Message Searching for driver manifest files
validation INFO Loader Message    In following locations:
validation INFO Loader Message       /opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
validation INFO Loader Message    Found the following files:
validation INFO Loader Message       /opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
validation INFO Loader Message Found ICD manifest file /opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json, version 1.0.0
validation INFO Loader Message Insert instance layer "VK_LAYER_KHRONOS_validation" (/opt/homebrew/Cellar/vulkan-validationlayers/1.4.357.0/lib/libVkLayer_khronos_validation.dylib)
validation INFO Loader Message vkCreateInstance layer callstack setup to:
validation INFO Loader Message    <Application>
validation INFO Loader Message      ||
validation INFO Loader Message    <Loader>
validation INFO Loader Message      ||
validation INFO Loader Message    VK_LAYER_KHRONOS_validation
validation INFO Loader Message            Type: Explicit
validation INFO Loader Message            Enabled By: By the Application
validation INFO Loader Message            Manifest: /opt/homebrew/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json
validation INFO Loader Message            Library:  /opt/homebrew/Cellar/vulkan-validationlayers/1.4.357.0/lib/libVkLayer_khronos_validation.dylib
validation INFO Loader Message      ||
validation INFO Loader Message    <Drivers>
validation INFO mvk-info MoltenVK version 1.4.2, supporting Vulkan version 1.4.357.
	The following 154 Vulkan extensions are supported:
	VK_KHR_16bit_storage v1
	VK_KHR_8bit_storage v1
	VK_KHR_bind_memory2 v1
	VK_KHR_buffer_device_address v1
	VK_KHR_calibrated_timestamps v1
	VK_KHR_copy_commands2 v1
	VK_KHR_create_renderpass2 v1
	VK_KHR_dedicated_allocation v3
	VK_KHR_deferred_host_operations v4
	VK_KHR_depth_stencil_resolve v1
	VK_KHR_descriptor_update_template v1
	VK_KHR_device_group v4
	VK_KHR_device_group_creation v1
	VK_KHR_driver_properties v1
	VK_KHR_dynamic_rendering v1
	VK_KHR_dynamic_rendering_local_read v1
	VK_KHR_external_fence v1
	VK_KHR_external_fence_capabilities v1
	VK_KHR_external_memory v1
	VK_KHR_external_memory_capabilities v1
	VK_KHR_external_semaphore v1
	VK_KHR_external_semaphore_capabilities v1
	VK_KHR_format_feature_flags2 v2
	VK_KHR_fragment_shader_barycentric v1
	VK_KHR_get_memory_requirements2 v1
	VK_KHR_get_physical_device_properties2 v2
	VK_KHR_get_surface_capabilities2 v1
	VK_KHR_global_priority v1
	VK_KHR_image_format_list v1
	VK_KHR_imageless_framebuffer v1
	VK_KHR_incremental_present v2
	VK_KHR_index_type_uint8 v1
	VK_KHR_line_rasterization v1
	VK_KHR_load_store_op_none v1
	VK_KHR_maintenance1 v2
	VK_KHR_maintenance2 v1
	VK_KHR_maintenance3 v1
	VK_KHR_maintenance4 v2
	VK_KHR_maintenance5 v1
	VK_KHR_maintenance6 v1
	VK_KHR_maintenance7 v1
	VK_KHR_maintenance8 v1
	VK_KHR_maintenance9 v1
	VK_KHR_map_memory2 v1
	VK_KHR_multiview v1
	VK_KHR_portability_subset v1
	VK_KHR_present_id v1
	VK_KHR_present_id2 v1
	VK_KHR_present_wait v1
	VK_KHR_present_wait2 v1
	VK_KHR_push_descriptor v2
	VK_KHR_relaxed_block_layout v1
	VK_KHR_robustness2 v1
	VK_KHR_sampler_mirror_clamp_to_edge v3
	VK_KHR_sampler_ycbcr_conversion v14
	VK_KHR_separate_depth_stencil_layouts v1
	VK_KHR_shader_draw_parameters v1
	VK_KHR_shader_expect_assume v1
	VK_KHR_shader_float_controls v4
	VK_KHR_shader_float_controls2 v1
	VK_KHR_shader_float16_int8 v1
	VK_KHR_shader_fma v1
	VK_KHR_shader_integer_dot_product v1
	VK_KHR_shader_maximal_reconvergence v1
	VK_KHR_shader_non_semantic_info v1
	VK_KHR_shader_quad_control v1
	VK_KHR_shader_relaxed_extended_instruction v1
	VK_KHR_shader_subgroup_extended_types v1
	VK_KHR_shader_subgroup_rotate v2
	VK_KHR_shader_subgroup_uniform_control_flow v1
	VK_KHR_shader_terminate_invocation v1
	VK_KHR_spirv_1_4 v1
	VK_KHR_storage_buffer_storage_class v1
	VK_KHR_surface v25
	VK_KHR_surface_maintenance1 v1
	VK_KHR_surface_protected_capabilities v1
	VK_KHR_swapchain v70
	VK_KHR_swapchain_maintenance1 v1
	VK_KHR_swapchain_mutable_format v1
	VK_KHR_synchronization2 v1
	VK_KHR_timeline_semaphore v2
	VK_KHR_uniform_buffer_standard_layout v1
	VK_KHR_variable_pointers v1
	VK_KHR_vertex_attribute_divisor v1
	VK_KHR_vulkan_memory_model v3
	VK_KHR_zero_initialize_workgroup_memory v1
	VK_EXT_4444_formats v1
	VK_EXT_buffer_device_address v2
	VK_EXT_calibrated_timestamps v2
	VK_EXT_debug_marker v4
	VK_EXT_debug_report v10
	VK_EXT_debug_utils v2
	VK_EXT_depth_clip_control v1
	VK_EXT_descriptor_indexing v2
	VK_EXT_extended_dynamic_state v1
	VK_EXT_extended_dynamic_state2 v1
	VK_EXT_extended_dynamic_state3 v2
	VK_EXT_external_memory_host v1
	VK_EXT_external_memory_metal v1
	VK_EXT_fragment_shader_interlock v1
	VK_EXT_global_priority v2
	VK_EXT_global_priority_query v1
	VK_EXT_hdr_metadata v3
	VK_EXT_headless_surface v1
	VK_EXT_host_image_copy v1
	VK_EXT_host_query_reset v1
	VK_EXT_image_2d_view_of_3d v1
	VK_EXT_image_robustness v1
	VK_EXT_index_type_uint8 v1
	VK_EXT_inline_uniform_block v1
	VK_EXT_layer_settings v2
	VK_EXT_legacy_dithering v2
	VK_EXT_line_rasterization v1
	VK_EXT_load_store_op_none v1
	VK_EXT_memory_budget v1
	VK_EXT_metal_objects v2
	VK_EXT_metal_surface v1
	VK_EXT_non_seamless_cube_map v1
	VK_EXT_pipeline_creation_cache_control v3
	VK_EXT_pipeline_creation_feedback v1
	VK_EXT_pipeline_robustness v1
	VK_EXT_post_depth_coverage v1
	VK_EXT_primitive_topology_list_restart v1
	VK_EXT_private_data v1
	VK_EXT_provoking_vertex v1
	VK_EXT_robustness2 v1
	VK_EXT_sample_locations v1
	VK_EXT_sampler_filter_minmax v2
	VK_EXT_scalar_block_layout v1
	VK_EXT_separate_stencil_usage v1
	VK_EXT_shader_atomic_float v1
	VK_EXT_shader_demote_to_helper_invocation v1
	VK_EXT_shader_stencil_export v1
	VK_EXT_shader_subgroup_ballot v1
	VK_EXT_shader_subgroup_vote v1
	VK_EXT_shader_viewport_index_layer v1
	VK_EXT_subgroup_size_control v2
	VK_EXT_surface_maintenance1 v1
	VK_EXT_swapchain_colorspace v5
	VK_EXT_swapchain_maintenance1 v1
	VK_EXT_texel_buffer_alignment v1
	VK_EXT_texture_compression_astc_hdr v1
	VK_EXT_tooling_info v1
	VK_EXT_vertex_attribute_divisor v3
	VK_AMD_gpu_shader_half_float v2
	VK_AMD_negative_viewport_height v1
	VK_AMD_shader_image_load_store_lod v1
	VK_AMD_shader_trinary_minmax v1
	VK_GOOGLE_display_timing v1
	VK_IMG_format_pvrtc v1
	VK_INTEL_shader_integer_functions2 v1
	VK_MVK_macos_surface v3
	VK_MVK_moltenvk v37
	VK_NV_fragment_shader_barycentric v1
validation INFO mvk-info GPU device:
	model: Apple M5
	type: Integrated
	vendorID: 0x106b
	deviceID: 0x1a07020a
	pipelineCacheUUID: 000028A2-1A07-020A-0000-000100000000
	GPU memory available: 12124 MB
	GPU memory used: 0 MB
	Metal Shading Language 4.0
	supports the following GPU Features:
		GPU Family Metal 4
		GPU Family Apple 10
		GPU Family Mac 1
		GPU Family Mac 2
		Read-Write Texture Tier 2
validation INFO mvk-info Created VkInstance for Vulkan version 1.2.357, as requested by app, with the following 4 Vulkan extensions enabled:
	VK_KHR_get_physical_device_properties2 v2
	VK_KHR_surface v25
	VK_EXT_debug_utils v2
	VK_EXT_metal_surface v1
validation INFO CURRENT-VALIDATION-ENABLED vkCreateInstance(): Current Validaiton Enabled:
  - Core Checks
  - Synchronization
  - Stateless Parameter
  - Object lifetime
  - Thread Safety
  - Handle Wrapping

validation layer VK_LAYER_KHRONOS_validation, synchronization validation on
validation INFO Loader Message Inserted device layer "VK_LAYER_KHRONOS_validation" (/opt/homebrew/Cellar/vulkan-validationlayers/1.4.357.0/lib/libVkLayer_khronos_validation.dylib)
validation INFO Loader Message vkCreateDevice layer callstack setup to:
validation INFO Loader Message    <Application>
validation INFO Loader Message      ||
validation INFO Loader Message    <Loader>
validation INFO Loader Message      ||
validation INFO Loader Message    VK_LAYER_KHRONOS_validation
validation INFO Loader Message            Type: Explicit
validation INFO Loader Message            Enabled By: By the Application
validation INFO Loader Message            Manifest: /opt/homebrew/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json
validation INFO Loader Message            Library:  /opt/homebrew/Cellar/vulkan-validationlayers/1.4.357.0/lib/libVkLayer_khronos_validation.dylib
validation INFO Loader Message      ||
validation INFO Loader Message    <Device>
validation INFO Loader Message        Using "Apple M5" with driver: "/opt/homebrew/Cellar/molten-vk/1.4.2/lib/libMoltenVK.dylib"
validation INFO mvk-info Vulkan semaphores using MTLEvent.
validation INFO mvk-info Descriptor sets binding resources using Metal3 argument buffers.
validation INFO mvk-info Created VkDevice to run on GPU Apple M5 with the following 2 Vulkan extensions enabled:
	VK_KHR_portability_subset v1
	VK_KHR_swapchain v70
validation INFO mvk-info Created 3 swapchain images with size (720, 720) and contents scale 1.0 in layer (null) (0xb245c8630) on screen Built-in Retina Display.
Error plot: 3 buckets from ablation.csv
Pass D presenting field image; phase only from here
passes=A,B,C
pass-a 0.179 ms
pass-a-empty 0.055 ms
Pass B solved 24 interface values, residual 4.08938e-08
pass-b 0.009 ms (fence)
RenderDoc: capture the first presented frame (Pass A, then Pass C and Pass D)
pass-c 189.417 ms
Pass C field 720x720, present 720x720, nonzero 454210, center (0.056, 0.000)
  height near bitten circle 0.041
  height near box 0.024
  height near rounded box 0.159
pass-d 0.023 ms
validation INFO mvk-info Destroyed VkDevice on GPU Apple M5 with 2 Vulkan extensions enabled.
validation INFO mvk-info Destroyed VkPhysicalDevice for GPU Apple M5 with 3 MB of GPU memory still allocated.
validation INFO mvk-info Destroying VkInstance for Vulkan version 1.2.357 with 4 Vulkan extensions enabled.
0
```

3. 
Run:
```
export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
./build/helmholtz-wods
```

Result:
```
helmholtz-wods — Walk on Decomposed Subdomains (C++)
Window: shared empty operator, Pass D phase. tiles 4x4, demo 0. [ ] Dirichlet, WASD moves the box, R resets.
Error plot: 3 buckets from ablation.csv
Pass D presenting field image; phase only from here
passes=A,B,C
pass-a 0.822 ms
pass-a-empty 0.115 ms
Pass B solved 24 interface values, residual 4.08938e-08
pass-b 0.008 ms (fence)
RenderDoc: capture the first presented frame (Pass A, then Pass C and Pass D)
pass-c 192.686 ms
Pass C field 720x720, present 720x720, nonzero 454210, center (0.056, 0.000)
  height near bitten circle 0.041
  height near box 0.024
  height near rounded box 0.159
pass-d 0.024 ms
```

Press '[':
```
passes=B,C
Pass B solved 24 interface values, residual 0.000
pass-b 0.016 ms (fence)
pass-c 177.792 ms
Pass C field 720x720, present 720x720, nonzero 454210, center (0.050, 0.000)
  height near bitten circle 0.037
  height near box 0.022
  height near rounded box 0.143
```

Press ']':
```
passes=B,C
Pass B solved 24 interface values, residual 0.000
pass-b 0.013 ms (fence)
pass-c 176.399 ms
Pass C field 720x720, present 720x720, nonzero 454210, center (0.056, 0.000)
  height near bitten circle 0.041
  height near box 0.024
  height near rounded box 0.159
```

Press 'D':
```
passes=A-local,B,C dirty=8 unique=22
pass-a 0.800 ms
Pass B solved 24 interface values, residual 0.000
pass-b 0.014 ms (fence)
pass-c 177.204 ms
Pass C field 720x720, present 720x720, nonzero 454661, center (0.056, 0.000)
  height near bitten circle 0.041
  height near box 0.025
  height near rounded box 0.159
```

Press 'R':
```
passes=A,B,C
pass-a 0.870 ms
pass-a-empty 0.125 ms
Pass B solved 24 interface values, residual 0.000
pass-b 0.015 ms (fence)
pass-c 178.733 ms
Pass C field 720x720, present 720x720, nonzero 454210, center (0.056, 0.000)
  height near bitten circle 0.041
  height near box 0.024
  height near rounded box 0.159
```

4. Ablation.csv:
```
64,4,0.085859,0.194770,2.268502
256,4,0.083057,0.194770,2.345017
1024,4,0.076641,0.194770,2.541343
256,8,0.060731,0.194770,3.207087
256,16,0.074045,0.194770,2.630424
```