### Non-uniform sampling (custom p).

#### Timing Results

| `k` | `n`  | `m`          | `randint`                                                | `randint_constrained`<br>(eager=False) | `randint_constrained`<br>(eager=True) |
| --- | ---- | ------------ | -------------------------------------------------------- | -------------------------------------- | ------------------------------------- |
| 100 | 1000 | 2            | <span style="color:#00aa00">**11.01 μsec ± 0.3%**</span> | 153.6 μsec ± 0.3%                      | 153.6 μsec ± 0.3%                     |
| 100 | 1000 | 4            | <span style="color:#00aa00">**10.12 μsec ± 4.6%**</span> | 155.0 μsec ± 0.4%                      | 155.5 μsec ± 0.5%                     |
| 100 | 1000 | 8            | <span style="color:#00aa00">**9.994 μsec ± 0.2%**</span> | 157.3 μsec ± 0.4%                      | 156.1 μsec ± 0.2%                     |
| 100 | 1000 | 16           | <span style="color:#00aa00">**9.970 μsec ± 0.3%**</span> | 160.9 μsec ± 0.8%                      | 158.0 μsec ± 0.9%                     |
| 100 | 1000 | 32           | <span style="color:#00aa00">**9.975 μsec ± 0.4%**</span> | 175.7 μsec ± 1.1%                      | 166.2 μsec ± 1.4%                     |
| 100 | 1000 | 64           | <span style="color:#00aa00">**9.998 μsec ± 0.3%**</span> | 204.5 μsec ± 1.3%                      | 178.3 μsec ± 0.4%                     |
| 100 | 1000 | 128          | <span style="color:#00aa00">**9.989 μsec ± 0.5%**</span> | 254.8 μsec ± 0.4%                      | 204.1 μsec ± 0.4%                     |
| 100 | 1000 | 256          | <span style="color:#00aa00">**9.985 μsec ± 0.4%**</span> | 316.8 μsec ± 0.6%                      | 258.2 μsec ± 0.5%                     |
| 100 | 1000 | 384          | <span style="color:#00aa00">**11.02 μsec ± 0.2%**</span> | 390.6 μsec ± 0.4%                      | 315.9 μsec ± 0.2%                     |
| 100 | 1000 | 512          | <span style="color:#00aa00">**9.986 μsec ± 0.5%**</span> | 475.9 μsec ± 0.2%                      | 392.7 μsec ± 0.4%                     |
| 100 | 1000 | 768          | <span style="color:#00aa00">**11.00 μsec ± 0.3%**</span> | 637.9 μsec ± 0.2%                      | 575.6 μsec ± 0.5%                     |
| 100 | 1000 | 1024         | <span style="color:#00aa00">**9.992 μsec ± 0.5%**</span> | 936.7 μsec ± 0.4%                      | 903.3 μsec ± 0.5%                     |
|     |      | **Geomean:** | <span style="color:#00aa00">**10.24 μsec ± 0.7%**</span> | 275.9 μsec ± 0.5%                      | 249.9 μsec ± 0.5%                     |

#### Accuracy Results

| `k` | `n`  | `m`       | `randint`                                   | `randint_constrained`<br>(eager=False)        | `randint_constrained`<br>(eager=True)         |
| --- | ---- | --------- | ------------------------------------------- | --------------------------------------------- | --------------------------------------------- |
| 100 | 1000 | 2         | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 4         | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 8         | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 16        | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 32        | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 64        | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 128       | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 256       | 0.0%                                        | 98.5%                                         | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 384       | 0.0%                                        | 0.5%                                          | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 512       | 0.0%                                        | 0.0%                                          | <span style="color:#00aa00">**43.5%**</span>  |
| 100 | 1000 | 768       | <span style="color:#00aa00">**0.0%**</span> | <span style="color:#00aa00">**0.0%**</span>   | <span style="color:#00aa00">**0.0%**</span>   |
| 100 | 1000 | 1024      | <span style="color:#00aa00">**0.0%**</span> | <span style="color:#00aa00">**0.0%**</span>   | <span style="color:#00aa00">**0.0%**</span>   |
|     |      | **Mean:** | 0.00%                                       | 66.58%                                        | <span style="color:#00aa00">**78.62%**</span> |
