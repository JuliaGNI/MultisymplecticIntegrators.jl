- **`ScalarLawProblem` takes an exact solution, and `solution_error` measures a run against it.** The
  keyword `solutions = (; u = (t, x, params) -> …)` is optional. `solution_error(problem, result)`
  gives the largest error on the output grid for each stored step, and `nothing` for a problem
  without an exact solution. An exact solution that is not finite is an error, and so is a deviation
  that overflows the element type of the problem.
