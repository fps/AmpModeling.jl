import Flux

mse = Flux.mse

square(x) = x^2

mean(xs) = sum(xs) / length(xs)

mean(f, xs) = sum(f, xs) / length(xs)

function esr_epoch(ys)
    energy = mean(square, ys)
    function(prediction, target)
        mse(prediction, target) / energy
    end
end

esr_batch(prediction, target) = mean(square, prediction .- target) / mean(square, target)

esr_item(prediction, target) = mean(sum(square, prediction .- target, dims=1) ./ sum(square, target, dims=1))

mild_esr_batch(prediction, target) = mean(square, prediction .- target) / (1 + sum(square, target))

"""
Calculates ESR like in Wright et. al. 2020

See: https://github.com/Alec-Wright/CoreAudioML/blob/bad9469f94a2fa63a50d70ff75f5eff2208ba03f/training.py
"""
esr_wright2020(prediction, target) = mean(square, prediction .- target) / (0.00001 + sum(square, target))

"""
Calculates f(m(inp), out)
"""
loss(f, m, inp, out) = f(m(inp), out)

