include("filter.jl")

import DSP

simple_amp(f1, f2, g1, g2, g3) = Flux.Chain(
    Filter(
        1,
        Float32.(DSP.remez(100, [(0, 0.9*f1) => g1, (1.1*f1, 0.9*f2) => g2, (1.1*f2, 0.5) => g3]))
    ),
    x -> tanh.(x),
    Filter(
        1,
        Float32.(DSP.digitalfilter(DSP.Lowpass(0.25), DSP.FIRWindow(DSP.hamming(100))))
    )
)
