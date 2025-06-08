module NAM

module Wavenet

using ...AmpModeling

import Flux

struct Layer{D, IM, L}
    dilated::D
    input_mixer::IM
    linear::L
end

Flux.@layer Layer

offset(m::Layer) = offset(m.dilated)

Layer(bottom_input_channels, inner_channels, kernel_size, dilation, activation) = Layer(
    Flux.Conv((kernel_size,), inner_channels=>inner_channels, activation, dilation=dilation),
    Flux.Conv((1,), bottom_input_channels=>inner_channels, bias=false),
    Flux.Conv((1,), inner_channels=>inner_channels)
)

function(m::Layer)(x, input)
    x_d = m.dilated(x)
    x_im = x_d + m.input_mixer(valid(input, x_d))
    x_l = m.linear(x_im)
    offsetadd(x_l, x), x_im
end

struct Block{IR, L, HR}
    input_rechannel::IR
    layers::L
    head_rechannel::HR
end

Flux.@layer Block

offset(m::Block) = sum(offset, m.dilated)

Block(bottom_input_channels, input_channels, inner_channels, head_channels, dilation_base, num_dilations, kernel_size, activation) = Block(
    Flux.Conv((1,), input_channels => inner_channels, bias=false),
    [ Layer(bottom_input_channels, inner_channels, kernel_size, dilation_base^(n-1), activation) for n in 1:num_dilations ],
    Flux.Conv((1,), inner_channels => head_channels, bias=false)
)

function (m::Block)(x, input, head)
    x = m.input_rechannel(x)

    for n in 1:length(m.layers)
        x, layer_head = m.layers[n](x, input)
        if isnothing(head)
            head = layer_head
        else
            head = valid(head, layer_head) + layer_head
        end
    end
    
    x, m.head_rechannel(head)
end

struct Model{B, H}
    blocks::B
    head_scale::H
end

Flux.@layer Model

function(m::Model)(x)
    # See: https://github.com/FluxML/Zygote.jl/issues/1261
    input = identity(x)

    head = nothing
    
    for block in m.blocks
        x, head = block(x, input, head)
    end

    m.head_scale * head
end

Standard(input_channels = 1, output_channels = 1) = Model(
    [
        Block(input_channels, input_channels, 16, 8, 2, 10, 3, Flux.tanh),
        Block(input_channels, 16, 8, 1, 2, 10, 3, Flux.tanh)
    ],
    2f-2
)

end # Wavenet

end # NAM

offset(m::NAM.Wavenet.Layer) = offset(m.dilated)

offset(m::NAM.Wavenet.Block) = sum(offset, m.layers)

offset(m::NAM.Wavenet.Model) = sum(offset, m.blocks)
