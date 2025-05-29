# A type that holds on to its output

struct Cache{T}
  m::T
  out
end

function Cache(m)
  # Cache(m, zeros(Float32, 1, 1, 1))
  Cache(m, [[]])
end

function(c::Cache)(x)
  c.out[1] = [c.m(x)]
  c.out[1][1]
end 

Flux.@layer Cache trainable=(m,)

num_inputs(c::Cache) = num_inputs(c.m)

num_outputs(c::Cache) = num_outputs(c.m)

offset(c::Cache) = offset(c.m)

# Another attempt at caching ;)

struct Cached{T} # <: Caching
  m::T
end

Flux.@layer Cached

struct Uncached{T}
  m::T
end

Flux.@layer Uncached

offset_view(x, offset) = view(x, (1+offset):size(x,1), :, :)

function(c::Cached)(x)
  y = c.m(first(x))
  (y, y, map(x->offset_view(x, offset(c.m)), Base.tail(x))...)
end

function(c::Uncached)(x) 
  # (c.m(first(x)), Base.tail(x)...)
  (c.m(first(x)), map(x->offset_view(x, offset(c.m)), Base.tail(x))...)
end

function CConv(size, channels, activation, dilation=1, groups=1)
  m = Flux.Conv(size, channels, activation, dilation=dilation, groups=groups)
  Cached(m)
end

function CSkipConv(size, channels, activation, dilation=1, groups=1)
  c = Cached(Flux.Conv(size, channels, activation, dilation=dilation, groups=groups))
  o = offset(c)
  Flux.SkipConnection(
    c, 
    (mx, x) -> (first(mx) .+ first(x)[(1+o):end, :, :], Base.tail(mx)...)
  )
end

function USkip(m)
  o = offset(m)
  Flux.SkipConnection(
    m, 
    (mx, x) -> (first(mx) .+ first(x)[(1+o):end, :, :], Base.tail(mx)...)
  )
end

function UConv(size, channels, activation=x->x, dilation=1, groups=1)
  Uncached(Flux.Conv(size, channels, activation, dilation=dilation, groups=groups))
end

offset(c::Cached) = offset(c.m)

offset(c::Uncached) = offset(c.m)

#  function(c::Cached{Flux.Conv{a,b,c,d,e}} where {a,b,c,d,e})(x)
#    @info "conv"
#    y = c.m(first(x))
#    (y, y, Base.tail(x)...)
#  end

