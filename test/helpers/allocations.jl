# Warm minimum-allocation measurement through a function barrier. The positional `n` overload
# avoids keyword collisions with `f`.
function min_allocated(n::Int, f::F, args...; kw...) where {F}
    f(args...; kw...)
    best = typemax(Int)
    for _ in 1:n
        b = @allocated f(args...; kw...)
        b < best && (best = b)
    end
    return best
end

min_allocated(f::F, args...; kw...) where {F} = min_allocated(5, f, args...; kw...)
