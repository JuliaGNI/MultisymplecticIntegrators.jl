# Minimum-of-n warm allocation measurement through a function barrier.
#
# One untimed warm-up call compiles the target before `n` measured readings; taking the minimum
# filters out stray runtime or cross-thread allocations that can appear in a single `@allocated`
# reading. The positional `n` overload avoids keyword collisions with `f`.

function min_allocated(n::Int, f::F, args...; kw...) where {F}
    n >= 1 || throw(ArgumentError("min_allocated requires n >= 1, got $n"))
    f(args...; kw...)
    bytes = typemax(Int)
    for _ in 1:n
        bytes = min(bytes, @allocated f(args...; kw...))
    end
    return bytes
end

min_allocated(f::F, args...; kw...) where {F} = min_allocated(5, f, args...; kw...)
