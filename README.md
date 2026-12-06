<a id="readme-top"></a>

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT License][license-shield]][license-url]

<div align="center">
  <h1 align="center">helmholtz-wods</h1>

  <p align="center">
    2D Helmholtz wave height in a tank, solved with Walk on Decomposed Subdomains.
    <br />
    <br />
    <!-- Placeholder. Replace with the GitHub Pages URL. -->
    <a href="#">View Demo</a>
  </p>
</div>



<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#hardware">Hardware</a></li>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>



## About The Project

<div align="center">
  <a href="https://github.com/kimnattanan/helmholtz-wods">
    <img src="images/screenshot.gif" alt="Screenshot" width="640" height="320">
  </a>
</div>

This program computes a complex 2D Helmholtz field in a rectangular tank and draws the wave height. Obstacles are signed-distance shapes, so the solver has no volume mesh. The default scene places a bitten circle (a circle cut by another circle), a box, and a rounded box in the water. Each obstacle is zero-Neumann. The outer wall is Dirichlet, `1 − x` when the amplitude is 1.

The method follows [Walk on Decomposed Subdomains](https://clementjambon.github.io/wods/index.html) (Jambon et al., ACM TOG / SIGGRAPH 2026). The tank is cut into rectangular tiles. Walk on Stars estimates a transport operator on the co-edges, including the zero-Neumann obstacle boundary. Empty tiles share one operator. A linear system `I − Q` produces the interface values, and short walks fill the field. Displayed height is the real part of that field after a phase rotation, so the animation does not re-solve the field.

The goal is a hybrid relative RMSE at least **1.5×** lower than pure Walk on Stars at the same walk budget. Every obstacle SDF in this repository is hand-written.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



### Built With

* [![C++][C++]][C++-url]
* [![CMake][CMake]][CMake-url]
* [![Vulkan][Vulkan]][Vulkan-url]
* [![MoltenVK][MoltenVK]][MoltenVK-url]
* [![GLFW][GLFW]][GLFW-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>



## Getting Started

Evaluated on the machine below. Package versions are the installed builds recorded in [`docs/freeze-w5.txt`](docs/freeze-w5.txt) on 6 Dec 2026 (the version before the arrow in `brew info`).

### Hardware

* **GPU:** Apple M5, 10-core, built-in
* **Driver:** MoltenVK 1.4.2, the Vulkan ICD on Metal, macOS 26.7.3 (build 25G342)
* **Vulkan loader:** 1.4.357.0
* **Vulkan headers:** 1.4.357.0
* **glslang:** 16.5.0
* **GLFW:** 3.5.1
* **Compiler:** AppleClang 21.0.0.21000101

### Prerequisites

Homebrew packages used by the CMake build:

```sh
brew install molten-vk vulkan-loader vulkan-headers vulkan-validationlayers glslang glfw
```

CMake 3.20 or newer, and a C++20 compiler. On this Mac the generator is Unix Makefiles, so the build type is `CMAKE_BUILD_TYPE`.

### Installation

1. Clone the repository
   ```sh
   git clone https://github.com/kimnattanan/helmholtz-wods.git
   cd helmholtz-wods
   ```
2. Configure and build
   ```sh
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_PREFIX_PATH="$(brew --prefix)"
   cmake --build build -j
   ```
3. Point the loader at the MoltenVK ICD and open the window
   ```sh
   export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
   ./build/helmholtz-wods
   ```

The instance enables portability enumeration, and the device enables `portability_subset`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



## Usage

The default window is 720×720, 16 walks per pixel, and a 4×4 tile grid on `make_example_scene`. Startup runs Pass A, the CPU `I − Q` solve, and Pass C. Later frames present Pass D.

The scene drawn by `make_example_scene`:

![Example scene](images/example_scene.png)

Press `[` and `]` to change the Dirichlet amplitude, WASD to move the box, and `R` to reset the scene.

`--demo` turns on Pass D demo shading (moving phase and the color mix). It stays off unless the flag is present. The **View Demo** link in the header is a placeholder until the GitHub Pages site is published.

```sh
./build/helmholtz-wods --help
./build/helmholtz-wods --demo
./build/helmholtz-wods --scene circle-box
./build/helmholtz-wods --res 1080 --walks-c 4 --tiles 4
./build/helmholtz-wods --pass-a
./build/helmholtz-wods --validate --frames 3
```

| Flag | Effect |
|---|---|
| `--scene example\|circle-box` | Default scene, or the circle-and-box scene |
| `--res N` | Window width and height |
| `--walks-c N` | Walks per pixel in Pass C |
| `--tiles N` | Tile grid `N×N` (`N ≥ 1`) |
| `--frames N` | Quit after N presented frames |
| `--demo` | Pass D demo shading |
| `--pass-a` | One Pass A dispatch, then exit |
| `--validate` | Khronos validation layer and sync validation |

Checks, with the same ICD export:

```sh
ctest --test-dir build --output-on-failure
./build/laplace-check
./build/helmholtz-check
./build/hybrid-check
./build/hybrid-check --scene example
./build/ablation-check
```

`laplace-check` passes when the empty-tank Walk on Stars estimate stays within 1% of `u = 1 − x`. `hybrid-check` passes when the GPU field matches the CPU field with relative RMSE at most `1e-2`. `ablation-check` compares the hybrid solver with pure Walk on Stars at equal walks per pixel. The target on that comparison is a hybrid relative RMSE at least 1.5× lower, at 256 walks per bucket and a 4×4 tile grid.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for the text. GLFW, Vulkan-Headers, Vulkan-Loader, MoltenVK, and glslang are Homebrew packages, not vendored here. Their licenses are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>



## Acknowledgments

* [Walk on Decomposed Subdomains](https://clementjambon.github.io/wods/index.html) — project page for Jambon et al., *Walk on Decomposed Subdomains*, ACM Transactions on Graphics (SIGGRAPH) 2026. [doi:10.1145/3811340](https://doi.org/10.1145/3811340)
* Sawhney, Miller, Gkioulekas, and Crane, *Walk on Stars: A Grid-Free Monte Carlo Method for PDEs with Neumann Boundary Conditions*, ACM Transactions on Graphics 2023. [doi:10.1145/3592398](https://doi.org/10.1145/3592398)
* [Img Shields](https://shields.io)
* Assistant sessions are listed in [`docs/AI-use-log.md`](docs/AI-use-log.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>



[contributors-shield]: https://img.shields.io/github/contributors/kimnattanan/helmholtz-wods.svg?style=for-the-badge
[contributors-url]: https://github.com/kimnattanan/helmholtz-wods/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/kimnattanan/helmholtz-wods.svg?style=for-the-badge
[forks-url]: https://github.com/kimnattanan/helmholtz-wods/network/members
[stars-shield]: https://img.shields.io/github/stars/kimnattanan/helmholtz-wods.svg?style=for-the-badge
[stars-url]: https://github.com/kimnattanan/helmholtz-wods/stargazers
[issues-shield]: https://img.shields.io/github/issues/kimnattanan/helmholtz-wods.svg?style=for-the-badge
[issues-url]: https://github.com/kimnattanan/helmholtz-wods/issues
[license-shield]: https://img.shields.io/github/license/kimnattanan/helmholtz-wods.svg?style=for-the-badge
[license-url]: https://github.com/kimnattanan/helmholtz-wods/blob/main/LICENSE
[repo-url]: https://github.com/kimnattanan/helmholtz-wods
[C++]: https://img.shields.io/badge/C%2B%2B-00599C?style=for-the-badge&logo=cplusplus&logoColor=white
[C++-url]: https://isocpp.org/
[CMake]: https://img.shields.io/badge/CMake-064F8C?style=for-the-badge&logo=cmake&logoColor=white
[CMake-url]: https://cmake.org/
[Vulkan]: https://img.shields.io/badge/Vulkan-AC162C?style=for-the-badge&logo=vulkan&logoColor=white
[Vulkan-url]: https://www.vulkan.org/
[MoltenVK]: https://img.shields.io/badge/MoltenVK-1.4.2-000000?style=for-the-badge
[MoltenVK-url]: https://github.com/KhronosGroup/MoltenVK
[GLFW]: https://img.shields.io/badge/GLFW-3.5.1-7B68EE?style=for-the-badge
[GLFW-url]: https://www.glfw.org/
