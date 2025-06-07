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

Layer(bottom_input_channels, inner_channels, kernel_size, dilation, activation) = Layer(
    Flux.Conv((kernel_size,), inner_channels=>inner_channels, activation, dilation=dilation),
    Flux.Conv((1,), inner_channels=>inner_channels),
    Flux.Conv((1,), bottom_input_channels=>inner_channels),
    Flux.Conv((1,), inner_channels=>inner_channels)
)

function(m::Layer)(x, input, head)
    x_in = copy(x)
    x_d = m.dilated(x)
    # Todo: revert change and check if it works better
    x_head = m.head_mixer(x_d)
    head = if isnothing(head); x_head; else; offsetadd(x_head, head); end
    x_im = x_d + m.input_mixer(input[(end-size(x_d, 1)+1):end, :, :])
    x_im, head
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
        x, head = m.layers[n](x, input, head)
    end
    
    x, m.head_rechannel(head)
end

struct Model{B, OM}
    blocks::B
    output_mixer::OM
end

Flux.@layer Model

Model(input_channels, output_channels, blocks) = Model(
    blocks,
    Flux.Conv((1,), sum(x->num_outputs(x.layers[1].head_mixer), blocks)=>output_channels)
)

function(m::Model)(x)
    input = copy(x)

    head = nothing
    
    for block in m.blocks
        x, head = block(x, input, head)
    end

    2f-2 * head
end

Standard(input_channels = 1, output_channels = 1) = Model(
    input_channels, output_channels,
    [
        Block(input_channels, input_channels, 16, 8, 2, 10, 3, Flux.tanh),
        Block(input_channels, 16, 8, 1, 2, 10, 3, Flux.tanh)
    ]
)

end # Wavenet

end # NAM

offset(m::NAM.Wavenet.Layer) = offset(m.dilated)

offset(m::NAM.Wavenet.Block) = sum(offset, m.layers)

offset(m::NAM.Wavenet.Model) = sum(offset, m.blocks)
