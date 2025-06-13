module IntermediateSupervision

using ...AmpModeling

import Flux

struct Model{L, PL}
    layers::L
    prediction_layer_indices::PL
end

Flux.@layer Model

function(m::Model)(x)
    x = identity(x)

    y = []
    
    for n in 1:length(m.layers)
        x = m.layers[n](x)
        if n in m.prediction_layer_indices
            y = [y..., x[:, 1:num_outputs(m.layers), :]]
        end
    end

    y
end

function TestModel(num_inputs)
    Flux.Chain(
        Flux.Conv((3,), num_inputs=>16, Flux.tanh),
        [Flux.Conv((3,), 16=>16, Flux.tanh, dilation=2^n) for n in 0:9]...,
        Flux.Conv((1,), 16=>8, Flux.tanh),
        [Flux.Conv((3,), 8=>8, Flux.tanh, dilation=2^n) for n in 0:9]...,
        Flux.Conv((1,), 8=>1)
    )
end

function loss(f, weights)
    function(prediction, target)
        sum(x -> f(valid(x[1], target), target) * x[2], zip(prediction, weights)) / length(prediction)
    end
end

end # IntermediateSupervision

offset(m::IntermediateSupervision.Model) = offset(m.layers)
