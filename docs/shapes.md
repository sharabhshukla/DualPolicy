# Field shapes

| binding | per-scenario shape | tensor shape |
|---|---|---|
| `dp.rhs(row)`, `dp.linear_cost(x)`, `dp.target(e)`, `dp.affine()` | `()` | `[B]` |
| `dp.rhs([r0..r_{n-1}])`, `dp.target([e0..])`, `dp.affine(n)` | `(n,)` | `[B, n]` |
| length-one list `dp.target([x])` | `(1,)` | `[B, 1]` (not `[B]`) |

* `B ≥ 1` must agree across all fields. `B = 1` is kept as a dimension.
* Nothing is broadcast. Share a value across scenarios with an explicit
  `t.expand(B)`; expanded and other non-contiguous views are fine.
* `out.marginal[name]` has exactly the shape of the tensor you passed.
  `out.values[name]` is `[B]` or `[B, n]`.
* Keyword order is irrelevant; different calls may use different `B`.

## Matrices and time series `[B, T, d]`

DualPolicy fields are at most vectors. To bind a `[B, T, d]` tensor, list the
handles in C (row-major) order and flatten the tensor the same way:

```python
flat_rows = [rows[t][k] for t in range(T) for k in range(d)]   # C order
layer = dp.compile(m, inputs={"need": dp.rhs(flat_rows)}, targets=...,
                   outputs={"x": dp.output([x[t][k] for t in range(T) for k in range(d)])})
out = layer(need=need.reshape(B, T * d), ...)     # flatten
x = out.values["x"].reshape(B, T, d)               # unflatten
```

This round trip is tested in `tests/test_compile_native.py::test_flatten_unflatten_time_series`.
