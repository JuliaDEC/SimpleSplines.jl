# Minimum allocation over `n` warm readings after one warm-up call, through a function
# barrier so concrete argument types are specialised and a stray runtime allocation on a
# single reading does not fail the test.
function min_allocated(n::Int, f::F, args...; kw...) where {F}
    f(args...; kw...)
    bytes = typemax(Int)
    for _ in 1:n
        bytes = min(bytes, @allocated f(args...; kw...))
    end
    return bytes
end
min_allocated(f::F, args...; kw...) where {F} = min_allocated(5, f, args...; kw...)
