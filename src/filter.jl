import Flux
import DSP

Filter(channels, coeffs) =  Flux.Conv(repeat(coeffs, 1, 1, channels), groups=channels)

function OctaveFilters(N)
    f = [ DSP.digitalfilter(DSP.Lowpass(0.5^n), DSP.Butterworth(2)) for n in 1:N ]

    function(input)
        @assert size(input, 2) == 1
        @assert size(input, 3) == 1
        output = similar(input, size(input, 1), N+1, 1)
        output[:,1,1] = input
        for n in 1:N
            output[:,1+n,1] = DSP.filt(f[n], input)
        end
        output
    end
end
