module AmpModeling

import Flux

function leakyhardtanh(x)
  if x < -1
    return 0.5f0*x-0.5f0
  end
  if x > 1
    return 0.5f0*x+0.5f0
  end
  return x
end

# Pimping Flux.jl to make things easier

num_inputs(l::Flux.Conv) = size(l.weight, 2) * l.groups

num_outputs(l::Flux.Conv) = size(l.weight, 3)

num_inputs(l::Flux.Chain) = num_inputs(l[1])

num_outputs(l::Flux.Chain) = num_outputs(l[end])

offset(x) = 0

offset(c::Flux.Conv) = (size(c.weight, 1) - 1) * c.dilation[1]

offset(c::Flux.Chain) = sum(offset,c)

offset(c::Flux.SkipConnection) = offset(c.layers)

# Tyoe parameters for the SkipConnections

struct Add
  offset
end

function(a::Add)(mx, x)
  mx .+ x[(1+a.offset):end, :, :]
end

struct Average
  offset
end

function(a::Average)(mx, x)
  (mx .+ x[(1+a.offset):end, :, :]) ./ 2
end

struct Mix{M}
  offset
  mixer::M
end

Flux.@layer Mix trainable=(mixer,)

function(a::Mix)(mx, x)
  (mx .+ a.mixer(x[(1+a.offset):end, :, :]))
end

struct Concatenate
  offset
end

function(c::Concatenate)(mx, x)
  cat(mx, x[(1+c.offset):end, :, :], dims=2)
end

# Some skip connection types

function AdditiveSkipConnection(layer)
  Flux.SkipConnection(
    layer, 
    Add(offset(layer))
  )
end

function AveragingSkipConnection(layer)
  Flux.SkipConnection(
    layer, 
    Average(offset(layer))
  )
end

function MixingSkipConnection(layer)
  Flux.SkipConnection(
    layer,
    Mix(offset(layer), Flux.Conv((1,), num_outputs(layer)=>num_outputs(layer)))
  )
end

function ConcatenativeSkipConnection(layer)
  Flux.SkipConnection(
    layer,
    Concatenate(offset(layer))
  )
end

num_inputs(l::Flux.SkipConnection) = num_inputs(l.layers)

add_channels(inp, out, op::Add) = inp

add_channels(inp, out, op::Concatenate) = inp + out

num_outputs(l::Flux.SkipConnection) = add_channels(num_inputs(l.layers), num_outputs(l.layers), l.connection)

function DilationBlock(dilation, channels, channels_per_group, kernel_size, activation)
  Flux.Chain(
    Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels,channels_per_group), dilation = 2^n),
    Flux.Conv((1,), channels=>channels, activation),
  ) 
end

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


# A type that circularly shifts the channel dimension

struct CircShift{S,T}
  m::S
  shift::T
end

function(c::CircShift)(x)
  circshift(c.m(x), (0, c.shift, 0))
end

num_inputs(c::CircShift) = num_inputs(c.m)

num_outputs(c::CircShift) = num_outputs(c.m)

offset(c::CircShift) = offset(c.m)

# Models

struct Wright2020
  dilated_layers
  linear_layers
  linear_mixer

  function Wright2020(num_dilations, width, kernel_size, activation)
    dilated_layers = [ 
      Flux.SkipConnection(
        Flux.Conv((kernel_size,), (if k == 0; 1; else; width; end)=>width, activation, dilation=2^k), 
        (mx, x) -> x[(1+(kernel_size-1)*2^k):end,:,:] .+mx
      ) 
      for k in 0:(num_dilations-1) 
    ]
    linear_layers = [ Flux.Conv((1,), width=>width) for k in 1:(num_dilations-1) ]
    linear_mixer = Flux.Conv((1,), num_dilations*width=>1)
    new(dilated_layers, linear_layers, linear_mixer)
  end

  function Wright2020(d, l1, l2)
    new(d, l1, l2)
  end

end

# function offset(m::Wright2020); 2^length(m.dilated_layers) - 1; end
offset(m::Wright2020) = sum(offset, m.dilated_layers) + sum(offset, m.linear_layers) + offset(m.linear_mixer)

function(m::Wright2020)(x)
  depth = length(m.dilated_layers)
  k = size(x,1)-2^depth
  # outs = similar(x,k+1,0,size(x,3))
  outs =[]
  for n in 1:depth
    out = m.dilated_layers[n](x)
    l = size(out,1)
    # outs = cat(outs, out[(l-k):end,:,:], dims=2)
    outs = [outs..., (@view out[(l-k):end,:,:])]
    if n < depth
      x = m.linear_layers[n](out)
    else
      x = out
    end
  end 
  m.linear_mixer(cat(outs..., dims=2))
  # x
end

struct Wright2020Grouped{D, L1, L2}
  dilated_layers::D
  linear_layers::L1
  linear_mixer::L2
end

function offset(m::Wright2020Grouped); 2^length(m.dilated_layers) - 1; end

function Wright2020Grouped(num_dilations, width, kernel_size, activation)
  dilated_layers = [ 
    AdditiveSkipConnection(
      Flux.Conv((kernel_size,), (if k == 0; 1; else; width; end)=>width, activation, dilation=2^k)
    ) 
    for k in 0:(num_dilations-1) 
  ]
  linear_layers = [ Flux.Conv((1,), width=>width, groups=width) for k in 1:(num_dilations-1) ]
  linear_mixer = Flux.Chain(
    Flux.Conv((1,), num_dilations*width=>num_dilations, activation, groups=num_dilations),
    Flux.Conv((1,), num_dilations=>1)
  )
  Wright2020Grouped(dilated_layers, linear_layers, linear_mixer)
end

function(m::Wright2020Grouped)(x)
  depth = length(m.dilated_layers)
  k = size(x,1)-2^depth
  # outs = similar(x,k+1,0,size(x,3))
  outs = []
  for n in 1:depth
    out = m.dilated_layers[n](x)
    l = size(out,1)
    # outs = cat(outs, out[(l-k):end,:,:], dims=2)
    outs = [outs..., out[(l-k):end,:,:]]
    if n < depth
      x = m.linear_layers[n](out)
    else
      x = out
    end
  end 
  m.linear_mixer(cat(outs..., dims=2))
end

Flux.@layer Wright2020Grouped

function Wright2020Cached(dilations, width, groups, kernel_sizes, activations)
  @assert length(dilations) == length(groups) == length(kernel_sizes) == length(activations)
  depth = length(dilations)

  Flux.Chain(
    x -> (x,),
    UConv((1,), 1=>width),
    [
      # Flux.Chain(
        CSkipConv((kernel_sizes[n],), width=>width, activations[n], dilations[n], groups[n])# ,
        # UConv((1,), width=>width)
      # )
      for n in 1:(depth-1)
    ]...,
    UConv((kernel_sizes[end],), width=>width, activations[end], dilations[end], groups[end]),
    x -> cat(x..., dims=2) ,
    Flux.Conv((1,), (depth*width)=>1)
  )
end

#  function Wright2020Cached(num_dilations, dilation, width, kernel_size, activation)
#    Flux.Chain(
#      x -> (x,),
#      UConv((1,), 1=>width),
#      [
#        Flux.Chain(
#          CSkipConv((kernel_size,), width=>width, activation, dilation^d),
#          UConv((1,), width=>width)
#        )
#        for d in 0:(num_dilations-2)
#      ]...,
#      UConv((kernel_size,), width=>width, activation, dilation^(num_dilations-1)),
#      x -> cat(x..., dims=2) ,
#      Flux.Conv((1,), (num_dilations*width)=>1)
#    )
#  end

function Schmidt2025Basic(num_dilations, num_blocks, channels, kernel_size, activation)
  inout_stages = Int(log2(channels))

  Flux.Chain(
    Flux.Conv((1,), 1=> channels),
    [
      Flux.Conv((kernel_size,), channels=>channels, activation, dilation = 2^n)
      for n in repeat(0:(num_dilations-1), num_blocks)
    ]...,
    [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
    Flux.Conv((1,), 1=>1),
  )
end

function Schmidt2025BasicResidual(num_dilations, dilation, num_blocks, num_convs, channels, group_channels, kernel_size, factored, activation)
  inout_stages = Int(log2(channels))

  Flux.Chain(
    Flux.Conv((1,), 1=> channels),
    [
      AdditiveSkipConnection(
      # AveragingSkipConnection(
        Flux.Chain(
          [ 
            if factored
              Flux.Chain(
                # Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels, 4), dilation = dilation^n),
                Flux.Conv((kernel_size,), channels=>channels, activation, dilation = dilation^n, groups=1),
                Flux.Conv((1,), channels=>channels, activation)
              )
            else
              Flux.Chain(
                Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels, group_channels), dilation = dilation^n)
              )
            end
            for m in 1:num_convs
          ]
        )
      )
      for n in repeat(0:(num_dilations-1), num_blocks)
    ]...,
    # [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
    Flux.Conv((kernel_size,), channels=>1, activation),
    Flux.Conv((1,), 1=>1),
  )
end

function Schmidt2025BasicResidualFactored(num_dilations, dilation, num_blocks, num_convs, channels, kernel_size, activation)
  inout_stages = Int(log2(channels))

  Flux.Chain(
    Flux.Conv((1,), 1=> channels),
    [
      # AdditiveSkipConnection(
      AveragingSkipConnection(
        Flux.Chain(
          [ 
            Flux.Conv((if m == 1; kernel_size; else; 1;end,), channels=>channels, activation, groups = if m == 1; channels; else; 1; end, dilation = dilation^n)
            for m in 1:num_convs
          ]
        )
      )
      for n in repeat(0:(num_dilations-1), num_blocks)
    ]...,
    # [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
    Flux.Conv((kernel_size,), channels=>1, activation),
    Flux.Conv((1,), 1=>1),
  )
end

function Schmidt2025BasicResidualCircShift(num_dilations, num_blocks, num_convs, channels, group_channels, shift, kernel_size, activation)
  inout_stages = Int(log2(channels))

  Flux.Chain(
    Flux.Conv((1,), 1=> channels),
    [
      # AdditiveSkipConnection(
      AveragingSkipConnection(
        Flux.Chain(
          [ 
            CircShift(
              Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels, group_channels), dilation = 2^n),
              shift
            )
            for m in 1:num_convs
          ]
        )
      )
      for n in repeat(0:(num_dilations-1), num_blocks)
    ]...,
    [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
    Flux.Conv((1,), 1=>1),
  )
end

function Schmidt2025BasicNConv(num_dilations, num_convs, channels, kernel_size, activation)
  inout_stages = Int(log2(channels))

  Flux.Chain(
    Flux.Conv((1,), 1=> channels),
    [
      Flux.Chain(
        Flux.Conv((kernel_size,), channels=>channels, activation, dilation = 2^d),
        Flux.Chain([ 
          Flux.Conv((kernel_size,), channels=>channels, activation) 
          for c in 1:num_convs
        ]...)
      )
      for d in 0:(num_dilations-1)
    ]...,
    [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
    Flux.Conv((1,), 1=>1),
  )
end

function Schmidt2025ResidualNConv(num_dilations, num_convs, channels, kernel_size, activation)
  inout_stages = Int(log2(channels))

  Flux.Chain(
    Flux.Conv((1,), 1=> channels),
    [
      AdditiveSkipConnection(
        Flux.Chain(
          [ 
            Flux.Conv((kernel_size,), channels=>channels, activation, dilation=2^d) 
            for c in 0:(num_convs-1)
          ]...
        )
      )
      for d in 0:(num_dilations-1)
    ]...,
    [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
    Flux.Conv((1,), 1=>1),
  )
end

function Schmidt2025GroupedResidualNConv(num_dilations, num_convs, channels, group_channels, kernel_size, activation)
  inout_stages = Int(log2(channels))

  Flux.Chain(
    Flux.Conv((1,), 1=> channels),
    [
      AdditiveSkipConnection(
        Flux.Chain(
          Flux.Conv((kernel_size,), channels=>channels, activation, groups=div(channels, group_channels), dilation = 2^d),
          [ 
            Flux.Conv((kernel_size,), channels=>channels, activation, dilation=2^d) 
            for c in 1:num_convs
          ]...
        )
      )
      for d in 0:(num_dilations-1)
    ]...,
    [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
    Flux.Conv((1,), 1=>1),
  )
end

function Schmidt2025(num_dilations, num_convs, channels, channels_per_group, kernel_size, activation)
  inout_stages = Int(log2(channels))

  Flux.Chain(
    Flux.Conv((1,), 1=> channels),
    [
      AdditiveSkipConnection(
        Flux.Chain(
          Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels,channels_per_group), dilation = 2^n),
          Flux.Conv((1,), channels=>channels, activation),
          [
            Flux.Chain(
              Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels,channels_per_group)),
              Flux.Conv((1,), channels=>channels, activation)
            )
            for k in 1:num_convs
          ]...
        )
      )
      for n in 0:(num_dilations-1)
    ]...,
    [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
    Flux.Conv((1,), 1=>1),
  )
end

function Schmidt2025Concatenative(num_dilations, channels, kernel_size, activation)
  inout_stages = Int(log2(channels))

  Flux.Chain(
    Flux.Conv((1,), 1=> channels),
    [
      ConcatenativeSkipConnection(
        Flux.Chain(
          Flux.Conv((kernel_size,), (n*channels)=>(n*channels), activation, dilation = 2^n),
          Flux.Conv((kernel_size,), (n*channels)=>channels, activation),
        )
      )
      for n in 1:num_dilations
    ]...,
    Flux.Conv((kernel_size,), (num_dilations+1)*channels=>channels, activation),
    [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
    Flux.Conv((1,), 1=>1),
  )
end

end # module
