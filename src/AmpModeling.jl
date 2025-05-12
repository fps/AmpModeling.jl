module AmpModeling

import Flux

num_inputs(l::Flux.Conv) = size(l.weight, 2) * l.groups

num_outputs(l::Flux.Conv) = size(l.weight, 3)

num_inputs(l::Flux.Chain) = num_inputs(l[1])

num_outputs(l::Flux.Chain) = num_outputs(l[end])

function offset(c::Flux.Conv)
  (size(c.weight, 1) - 1) * c.dilation[1]
end

function offset(c::Flux.Chain)
  sum(offset,c)
end

function offset(c::Flux.SkipConnection)
  offset(c.layers)
end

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

struct Concatenate
  offset
end

function(c::Concatenate)(mx, x)
  cat(mx, x[(1+c.offset):end, :, :], dims=2)
end

function AdditiveSkipConnection(layer)
  # @assert num_inputs(layer) == num_outputs(layer)
  Flux.SkipConnection(
    layer, 
    Add(offset(layer))
  )
end

function AveragingSkipConnection(layer)
  # @assert num_inputs(layer) == num_outputs(layer)
  Flux.SkipConnection(
    layer, 
    Average(offset(layer))
  )
end

function ConcatenativeSkipConnection(layer)
  # @assert num_inputs(layer) == num_outputs(layer)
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

mutable struct Cache{T}
  m::T
  out
end

# A type that holds on to its output

function Cache(m)
  Cache(m, nothing)
end

function(c::Cache)(x)
  c.out = c.m(x)
  c.out
end 

num_inputs(c::Cache) = num_inputs(c.m)

num_outputs(c::Cache) = num_outputs(c.m)

offset(c::Cache) = offset(c.m)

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

function(m::Wright2020)(x)
  depth = length(m.dilated_layers)
  k = size(x,1)-2^depth
  # outs = similar(x,k+1,0,size(x,3))
  outs =[]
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

struct Wright2020Grouped{D, L1, L2}
  dilated_layers::D
  linear_layers::L1
  linear_mixer::L2
end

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

function offset(m::Wright2020); 2^length(m.dilated_layers) - 1; end

function offset(m::Wright2020Grouped); 2^length(m.dilated_layers) - 1; end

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

function Schmidt2025BasicResidual(num_dilations, num_blocks, num_convs, channels, group_channels, kernel_size, activation)
  inout_stages = Int(log2(channels))

  Flux.Chain(
    Flux.Conv((1,), 1=> channels),
    [
      # AdditiveSkipConnection(
      AveragingSkipConnection(
        Flux.Chain(
          [ 
            Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels, group_channels), dilation = 2^n)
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
