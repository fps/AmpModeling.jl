# Type parameters for the SkipConnections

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
