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
        if (length(m.layers) - n +1) in m.prediction_layer_indices
            y = [x[:, 1:num_outputs(m.layers), :], y...]
        end
    end

    y
end

function TestModel(num_inputs)
    Flux.Chain(
        Flux.Conv((1,), num_inputs=>16),
        [Flux.Conv((3,), 16=>16, Flux.tanh, dilation=2^n) for n in 0:9]...,
        Flux.Conv((1,), 16=>8, Flux.tanh),
        [Flux.Conv((3,), 8=>8, Flux.tanh, dilation=2^n) for n in 0:9]...,
        Flux.Conv((1,), 8=>1)
    )
end

function TestModel2(num_inputs)
    Flux.Chain(
        Flux.Conv((1,), num_inputs=>16, Flux.tanh),
        Flux.Conv((2,), 16 => 16, Flux.tanh, dilation=1),
        Flux.Conv((2,), 16 => 15, Flux.tanh, dilation=2),
        Flux.Conv((2,), 15 => 15, Flux.tanh, dilation=4),
        Flux.Conv((2,), 15 => 14, Flux.tanh, dilation=8),
        Flux.Conv((2,), 14 => 14, Flux.tanh, dilation=16),
        Flux.Conv((2,), 14 => 13, Flux.tanh, dilation=32),
        Flux.Conv((2,), 13 => 13, Flux.tanh, dilation=64),
        Flux.Conv((2,), 13 => 12, Flux.tanh, dilation=128),
        Flux.Conv((2,), 12 => 12, Flux.tanh, dilation=256),
        Flux.Conv((2,), 12 => 11, Flux.tanh, dilation=512),
        Flux.Conv((2,), 11 => 11, Flux.tanh, dilation=1024),
        Flux.Conv((2,), 11 => 11, Flux.tanh, dilation=1),
        Flux.Conv((2,), 11 => 10, Flux.tanh, dilation=2),
        Flux.Conv((2,), 10 => 10, Flux.tanh, dilation=4),
        Flux.Conv((2,), 10 => 9, Flux.tanh, dilation=8),
        Flux.Conv((2,), 9 => 9, Flux.tanh, dilation=16),
        Flux.Conv((2,), 9 => 8, Flux.tanh, dilation=32),
        Flux.Conv((2,), 8 => 8, Flux.tanh, dilation=64),
        Flux.Conv((2,), 8 => 7, Flux.tanh, dilation=128),
        Flux.Conv((2,), 7 => 7, Flux.tanh, dilation=256),
        Flux.Conv((2,), 7 => 6, Flux.tanh, dilation=512),
        Flux.Conv((2,), 6 => 6, Flux.tanh, dilation=1024),        
        Flux.Conv((2,), 6 => 5, Flux.tanh),
        Flux.Conv((1,), 5 => 1)
    )
end

dblock(c, d) = [ Flux.Conv((3,), c => c, Flux.tanh, dilation=2^n) for n in 0:(d-1) ]

dblock2(c, d) = [ Flux.Conv((3,), c => c, Flux.tanh, dilation=2^n) for n in 0:(d-1) ]

function TestModel3(num_inputs)
    c = 8
    Flux.Chain(
        Flux.Conv((1,), num_inputs => c),
        dblock(c, 10)...,
        dblock(c, 9)...,
        dblock(c, 9)...,
        Flux.Conv((1,), c => 1)
    )
end

dc(k, c1, c2, d) = Flux.Conv((k,), c1=>c2, Flux.tanh, dilation=2^d)

cc(c1, c2) = Flux.Conv((1,), c1 => c2)

c = Flux.Chain

TestModel4(cin) = c(
    dc(1, cin, 4, 0),
    dc(48, 4, 4, 0),
    cc(4, 6),
    dc(21, 6, 6, 1),
    cc(6, 7),
    dc(15, 7, 7, 2),
    cc(7, 8),
    dc(12, 8, 8, 3),
    cc(8, 9),
    dc(9, 9, 9, 4),
    cc(9, 10),
    dc(7, 10, 10, 5),
    cc(10, 11),
    dc(6, 11, 11, 6),
    cc(11, 12),
    dc(5, 12, 12, 7),
    cc(12, 13),
    dc(4, 13, 13, 8),
    cc(13, 14),
    dc(3, 14, 14, 9),
    cc(14, 15),
    dc(3, 15, 15, 10),
    cc(15, 1)
)

cca(cap, c1, c2, d) = dc(Int(floor(cap/(c1*c2))), c1, c2, d)

TestModel5(cin, cap) = c(
    cc(cin, 4),
    cca(cap, 4, 6, 0),
    cca(cap, 6, 8, 1),
    cca(cap, 8, 10, 2),
    cca(cap, 10, 12, 3),
    cca(cap, 12, 16, 4),
    cca(cap, 16, 16, 5),
    cca(cap, 16, 16, 6),
    cca(cap, 16, 16, 7),
    cca(cap, 16, 16, 8),
    cca(cap, 16, 16, 9),
    cca(cap, 16, 16, 10),
    cca(cap, 16, 16, 0),
    cca(cap, 16, 16, 1),
    cca(cap, 16, 16, 2),
    cca(cap, 16, 16, 3),
    cca(cap, 16, 16, 4),
    cca(cap, 16, 16, 5),
    cca(cap, 16, 16, 6),
    cca(cap, 16, 16, 7),
    cca(cap, 16, 16, 8),

    cc(16, 1)
)

TestModel6(cin, cap) = c(
    cc(cin, 4),
    cca(cap, 4, 6, 0),
    cca(cap, 6, 8, 1),
    cca(cap, 8, 10, 2),
    cca(cap, 10, 12, 3),
    cca(cap, 12, 16, 4),
    cca(cap, 16, 16, 5),
    cca(cap, 16, 16, 6),
    cca(cap, 16, 16, 7),
    cca(cap, 16, 16, 8),
    cca(cap, 16, 16, 9),
    cca(cap, 16, 16, 10),
    cca(cap, 16, 16, 10),
    cca(cap, 16, 16, 9),
    cca(cap, 16, 16, 8),
    cca(cap, 16, 16, 7),
    cca(cap, 16, 16, 6),
    cca(cap, 16, 14, 5),
    cca(cap, 14, 12, 4),
    cca(cap, 12, 10, 3),
    cca(cap, 10, 8, 2),
    cca(cap, 8, 6, 1),    
    cca(cap, 6, 4, 0),
    cc(4, 1)
)

TestModel7(cin) = c(
    dc(5, cin, max(cin, 2), 0),
    dc(5, max(cin, 2), max(cin, 4), 1),
    dc(7, max(cin, 4), max(cin, 6), 2),
    dc(9, max(cin, 6), max(cin, 8), 3),
    dc(7, max(cin, 8), max(cin, 10), 4),
    dc(5, max(cin, 10), max(cin, 12), 5),
    dc(5, max(cin, 12), max(cin, 14), 6),
    dc(5, max(cin, 14), max(cin, 16), 7),
    dc(5, max(cin, 16), max(cin, 18), 8),
    dc(5, max(cin, 18), max(cin, 20), 9),
    dc(5, max(cin, 20), max(cin, 20), 0),
    dc(5, max(cin, 20), max(cin, 18), 1),
    dc(5, max(cin, 18), max(cin, 16), 2),
    dc(5, max(cin, 16), max(cin, 14), 3),
    dc(5, max(cin, 14), max(cin, 12), 4),
    dc(5, max(cin, 12), max(cin, 10), 5),
    dc(5, max(cin, 10), max(cin, 8), 6),
    dc(5, max(cin, 8), max(cin, 6), 7),
    dc(5, max(cin, 6), max(cin, 4), 8),
    dc(5, max(cin, 4), max(cin, 2), 9),
    cc(max(cin, 2), 1),
)

TestModel8(cin) = c(
    cc(cin, 8),
    cat([ dblock(8, 9) for n in 1:6 ]..., dims = 1)...,
    cc(8, 1)
)

TestModel9(cin) = c(
    cc(cin, 32),
    [ Flux.Conv((3,), 32=>32, Flux.tanh, dilation=2^n, groups=4) for n in 0:9]...,
    cc(32, 16),
    [ Flux.Conv((3,), 16=>16, Flux.tanh, dilation=2^n, groups=4) for n in 0:9]...,
    cc(16, 1)
)
    
function loss2(f, weights)
    function(predictions, target)
        sum(x -> f(valid(x[1], target), target) * x[2], zip(predictions, weights))
    end
end

function loss(f, weights, predictions, target)
    l = 0
    for n in 1:length(predictions)
        l += weights[n] * f(valid(predictions[n], target), target)
    end
    l
end


end # IntermediateSupervision

offset(m::IntermediateSupervision.Model) = offset(m.layers)
