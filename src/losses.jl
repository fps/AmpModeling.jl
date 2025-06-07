import Flux

mse = Flux.mse

square(x) = x^2

mean(xs) = sum(xs) / length(xs)

mean(f, xs) = sum(f, xs) / length(xs)

function esr_epoch(ys)
    energy = mean(square, ys)
    function(inp, out)
        mse(inp, out) / energy
    end
end

esr_batch(inp, out) = mean(square, inp .- out) / mean(square, out)

esr_item(inp, out) = mean(sum(square, inp .- out, dims=1) ./ sum(square, out, dims=1))

mild_esr_batch(inp, out) = mean(square, inp .- out) / (1 + sum(square, out))

"""
Calculates ESR like in Wright et. al. 2020

See: https://github.com/Alec-Wright/CoreAudioML/blob/bad9469f94a2fa63a50d70ff75f5eff2208ba03f/training.py
"""
esr_wright2020(inp, out) = mean(square, inp .- out) / (0.00001 + sum(square, out))

"""
Calculates f(m(inp), out)
"""
loss(f, m, inp, out) = f(m(inp), out)
