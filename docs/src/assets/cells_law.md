| problem | cell | r | cells | slabs | defect of the law | control |
|:--|:--|--:|--:|--:|--:|--:|
| wave | degree 3, (2, 2) | 0.35 | 9 | 26 | 2.18e-11 | 1.33e-02 |
| wave | degree 4, (3, 3) | 0.2625 | 9 | 35 | 2.32e-11 | 8.61e-03 |
| wave | degree 5, (3, 3) | 0.175 | 9 | 53 | 2.98e-11 | 6.00e-03 |
| wave | degree 5, (4, 3) | 0.175 | 9 | 53 | 2.57e-11 | 5.98e-03 |
| wave | degree 4, (3, 3), pair `z^5` | 0.1125 | 9 | 83 | 2.35e-11 | 3.64e-03 |
| wave | degree 4, (3, 3), pair `tanh` | 0.175 | 9 | 53 | 2.79e-11 | 6.09e-03 |
| kinks | degree 3, (2, 2) | 0.35 | 9 | 26 | 6.79e-09 | 1.65e-02 |
| kinks | degree 4, (3, 3) | 0.2625 | 9 | 35 | 7.29e-09 | 1.30e-02 |
| kinks | degree 5, (3, 3) | 0.175 | 9 | 53 | 4.12e-09 | 7.27e-03 |
| kinks | degree 5, (4, 3) | 0.175 | 9 | 53 | 3.98e-09 | 7.76e-03 |
| kinks | degree 4, (3, 3), pair `z^5` | 0.1125 | 9 | 83 | 2.76e-09 | 4.40e-03 |
| kinks | degree 4, (3, 3), pair `tanh` | 0.175 | 9 | 53 | 4.50e-09 | 7.19e-03 |

The *defect* is the largest residual of the local law over all cells and all slabs but the first,
times `h`, relative to the largest form on the time faces at the bottom of the slab. The first slab
is left out because no trace holds its bottom. The two problems, the element type, the quadrature of
the cells and the stop of the solves are those of the tables above, with `c = 1` and `T = 1.05 L`.
The two tangents are halved differences of converged runs that start `±1e-5` along two directions
with three waves on the interval. In the *control* a cell sees the flux on its left face with the
factor 1.1; it is the smallest over the slabs of the largest over the cells. The size of the control
depends on the tangents and on the number of cells.

Run on commit `5634bdcd` with Julia 1.13.6 on cortex-x925 with the load 12.
