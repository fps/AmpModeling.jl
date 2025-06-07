module NAM

module Wavenet

using ...AmpModeling

import Flux

struct Layer{D, L, IM, HM}
    dilated::D
    linear::L
    input_mixer::IM
    head_mixer::HM
end

Flux.@layer Layer

offset(m::Layer) = offset(m.dilated)

function Layer(input_channels, inner_channels, head_channels, kernel_size, dilation, activation)
    Layer(
        Flux.Conv((kernel_size,), inner_channels=>inner_channels, activation, dilation=dilation),
        Flux.Conv((1,), inner_channels=>inner_channels),
        Flux.Conv((1,), input_channels=>inner_channels),
        Flux.Conv((1,), inner_channels=>head_channels)
    )
end

function(m::Layer)(x, input, head)
    x_in = copy(x)
    x_d = m.dilated(x)
    x_im = x_d + m.input_mixer(input[(end-size(x_d, 1)+1):end, :, :])
    x_head = m.head_mixer(x_im)
    head = if isnothing(head); x_head; else; x_head + head[(end-size(x_head, 1)+1):end, :, :]; end
    x_im, head
end

struct Block{R, D, L, IM, OM}
    rechannel::R
    dilated::D
    linear::L
    input_mixer::IM
    output_mixer::OM
end

Flux.@layer Block

offset(m::Block) = sum(offset, m.dilated)

function Block(input_channels, head_channels, inner_channels, dilation_base, num_dilations, kernel_size, activation)
    rechannel = Flux.Conv((1,), input_channels => inner_channels, bias=false)
    dilated = [ Flux.Conv((kernel_size,), inner_channels => inner_channels, activation, dilation = dilation_base^(n-1)) for n in 1:num_dilations ]
    linear = [ Flux.Conv((1,), inner_channels => inner_channels) for n in 1:(num_dilations-1) ]
    input_mixer = [ Flux.Conv((1,), input_channels => inner_channels) for n in 3:num_dilations ]
    output_mixer = [ Flux.Conv((1,), inner_channels => head_channels) for n in 1:num_dilations ]
    Block(rechannel, dilated, linear, input_mixer, output_mixer)
end

function (m::Block)(x, input, head)
    x = m.rechannel(x)
    
    depth = length(m.dilated)
    k = offset(m)
    lx = size(x, 1)
    lo = lx - k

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

struct Model{B, OM}
    blocks::B
    output_mixer::OM
end

Flux.@layer Model

Model(input_channels, output_channels, blocks) = Model(blocks, Flux.Conv((1,), sum(x->num_outputs(x.output_mixer[1]), blocks)=>output_channels))

function(m::Model)(x)
    input = copy(x)

    head = nothing
    
    for block in m.blocks
        x, head = block(x, input, head)
    end

    head
end

Standard(input_channels = 1, output_channels = 1) = Model(
    input_channels, output_channels,
    [
        Block(1, 8, 16, 2, 10, 3, Flux.tanh),
        Block(8, 1, 8, 2, 10, 3, Flux.tanh)
    ]
)

end # Wavenet

end # NAM

offset(m::NAM.Wavenet.Layer) = offset(m.dilated)

offset(m::NAM.Wavenet.Block) = sum(offset, m.dilated)

offset(m::NAM.Wavenet.Model) = sum(offset, m.blocks)
