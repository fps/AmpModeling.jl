module AmpModeling

import Flux
import BenchmarkTools

# offset(x) = 0

offset(c::Flux.Conv) = (size(c.weight, 1) - 1) * c.dilation[1]

offset(c::Flux.Chain) = sum(offset, c)

offset(c::Flux.SkipConnection) = offset(c.layers)

export offset

num_inputs(l::Flux.Conv) = size(l.weight, 2) * l.groups

num_inputs(l::Flux.Chain) = num_inputs(l[1])

export num_inputs

num_outputs(l::Flux.Conv) = size(l.weight, 3)

num_outputs(l::Flux.Chain) = num_outputs(l[end])

export num_outputs

include("losses.jl")
include("cache.jl")
include("circshift.jl")
include("utils.jl")
include("activations.jl")
include("skip_connections.jl")

f <| x = f(x)

applyeach(fs, xs) = fs .<| xs

include("models/schmidt.jl")
include("models/nam.jl")
include("models/contracting.jl")
include("models/intermediate_supervision.jl")
include("filter.jl")
include("synthetic.jl")


# Pimping Flux.jl to make things easier

function DilationBlock(dilation, channels, channels_per_group, kernel_size, activation)
  Flux.Chain(
    Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels,channels_per_group), dilation = 2^n),
    Flux.Conv((1,), channels=>channels, activation),
  ) 
end


end # AmpModeling
