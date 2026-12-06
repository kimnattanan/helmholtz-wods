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
```

3. 
Run:
```
./build/helmholtz-wods --frames 3
./build/helmholtz-wods --res 1080 --walks-c 4 --frames 3
```

Result:
```
```

4. 
Run:
```
export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
./build/helmholtz-wods --res 720 --walks-c 1 --frames 3
```

Result:
```
```

5. 
Run:
```
./build/helmholtz-wods
```

Result:
```
```

Press '[':
```
```

Press ']':
```
```

Press 'D':
```
```

Press 'R':
```
```

6. 
Run:
```
./build/helmholtz-wods --validate --frames 3
```

Result
```

```

7. Ablation.csv:
```
```