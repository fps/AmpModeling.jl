import Flux

struct NAMWavenetBlock{D, L, IM, OM}
    dilated::D
    linear::L
    input_mixer::IM
    output_mixer::OM
end

Flux.@layer NAMWavenetBlock

offset(m::NAMWavenetBlock) = sum(offset, m.dilated)

function NAMWavenetBlock(input_channels, output_channels, intermediate_channels, dilation_base, num_dilations, kernel_size, activation)
    dilated = [ Flux.Conv((kernel_size,), (if n == 1; input_channels; else; intermediate_channels; end) => intermediate_channels, activation, dilation = dilation_base^(n-1)) for n in 1:num_dilations ]
    linear = [ Flux.Conv((1,), intermediate_channels => intermediate_channels) for n in 1:(num_dilations-1) ]
    input_mixer = [ Flux.Conv((1,), input_channels => intermediate_channels) for n in 2:num_dilations ]
    output_mixer = [ Flux.Conv((1,), intermediate_channels => output_channels) for n in 1:num_dilations ]
    NAMWavenetBlock(dilated, linear, input_mixer, output_mixer)
end

function (m::NAMWavenetBlock)(x)
    depth = length(m.dilated)
    k = offset(m)
    lx = size(x, 1)
    lo = lx - k

    input = copy(x)
    outs = 0
    
    for n in 1:depth
        out = m.dilated[n](x)

        l = size(out, 1)

        mixed_out = (1f0/50) * m.output_mixer[n](out[(end-lo+1):end, :, :])

        if n == 1
            outs = mixed_out
        else
            outs = outs + mixed_out
        end
        
        if n < depth
            if n > 1 && n < depth
                out = out + m.input_mixer[n-1](input[(end-l+1):end, :, :])
            end
            out = m.linear[n](out)
            if n > 1
                x = x[(end-l+1):end, :, :] + out
            else
                x = out
            end
        end
    end 

    outs
end

function NAMStandard()
    Flux.Chain(
        NAMWavenetBlock(1, 8, 16, 2, 10, 3, Flux.tanh),
        NAMWavenetBlock(8, 1, 8, 2, 10, 3, Flux.tanh)
    )
end
