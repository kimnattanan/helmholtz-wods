Start up:
```
helmholtz-wods — Walk on Decomposed Subdomains (C++)
Window: shared empty operator, Pass D phase. [ ] Dirichlet, WASD moves the box, R resets.
Error plot: 3 buckets from ablation.csv
Pass D presenting field image; phase only from here
passes=A,B,C
pass-a 0.975 ms
pass-a-empty 0.112 ms
Pass B solved 24 interface values, residual 2.34126e-08
pass-b 0.010 ms (fence)
RenderDoc: capture the first presented frame (Pass A, then Pass C and Pass D)
pass-c 194.435 ms
Pass C field 720x720, present 720x720, nonzero 454210, center (0.022, 0.000)
  height near bitten circle 0.025
  height near box 0.010
  height near rounded box 0.139
pass-d 0.022 ms
```

Press ']':
```
passes=B,C
Pass B solved 24 interface values, residual 0.000
pass-b 0.012 ms (fence)
pass-c 178.470 ms
Pass C field 720x720, present 720x720, nonzero 454210, center (0.024, 0.000)
  height near bitten circle 0.027
  height near box 0.011
  height near rounded box 0.153
```

Press '[':
```
passes=B,C
Pass B solved 24 interface values, residual 0.000
pass-b 0.011 ms (fence)
pass-c 178.261 ms
Pass C field 720x720, present 720x720, nonzero 454210, center (0.022, 0.000)
  height near bitten circle 0.025
  height near box 0.010
  height near rounded box 0.139
```

Press 'D':
```
passes=A-local,B,C dirty=8 unique=20
pass-a 0.793 ms
Pass B solved 24 interface values, residual 0.000
pass-b 0.015 ms (fence)
pass-c 177.428 ms
Pass C field 720x720, present 720x720, nonzero 454661, center (0.022, 0.000)
  height near bitten circle 0.025
  height near box 0.012
  height near rounded box 0.139
```

Press 'R':
```
passes=A,B,C
pass-a 0.798 ms
pass-a-empty 0.124 ms
Pass B solved 24 interface values, residual 0.000
pass-b 0.016 ms (fence)
pass-c 178.819 ms
Pass C field 720x720, present 720x720, nonzero 454210, center (0.022, 0.000)
  height near bitten circle 0.025
  height near box 0.010
  height near rounded box 0.139
```