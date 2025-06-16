module NAM

module Wavenet

using ...AmpModeling

import Flux

struct Layer{D, IM, L}
    dilated::D
    input_mixer::IM
    linear::L
    residual
end

Flux.@layer Layer

offset(m::Layer) = offset(m.dilated)

Layer(bottom_input_channels, inner_channels, kernel_size, dilation, activation, input_mixer, linear_layer, residual) = Layer(
    Flux.Conv((kernel_size,), inner_channels=>inner_channels, activation, dilation=dilation),
    if input_mixer; Flux.Conv((1,), bottom_input_channels=>inner_channels, bias=false); else; nothing; end,
    if linear_layer; Flux.Conv((1,), inner_channels=>inner_channels); else; nothing; end,
    residual
)

function(m::Layer)(x, input)
    x_d = m.dilated(x)

    if isnothing(m.input_mixer)
        x_im = x_d
    else
        x_im = x_d + m.input_mixer(valid(input, x_d))
    end

    if isnothing(m.linear)
        x_l = x_im
    else
        x_l = m.linear(x_im)
    end
    
    if m.residual
        offsetadd(x_l, x), x_im
    else
        x_l, x_im
    end
end

struct Block{IR, L, HR}
    input_rechannel::IR
    layers::L
    head_rechannel::HR
    readout_nth
end

Flux.@layer Block

offset(m::Block) = sum(offset, m.dilated)

Block(bottom_input_channels, input_channels, inner_channels, head_channels, dilation_base, num_dilations, kernel_size, activation, input_mixer, linear_layer, residual, readout_nth) = Block(
    Flux.Conv((1,), input_channels => inner_channels, bias=false),
    [ Layer(bottom_input_channels, inner_channels, kernel_size, dilation_base^(n-1), activation, input_mixer, linear_layer, residual) for n in 1:num_dilations ],
    Flux.Conv((1,), inner_channels => head_channels, bias=false),
    readout_nth
)

function (m::Block)(x, input, head)
    x = m.input_rechannel(x)

    for n in 1:length(m.layers)
        x, layer_head = m.layers[n](x, input)
        if (length(m.layers) - n) % m.readout_nth == 0
            if isnothing(head)
                head = layer_head
            else
                head = valid(head, layer_head) + layer_head
            end
        end
    end
    
    x, m.head_rechannel(valid(head, x))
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

Standard(input_channels = 1, output_channels = 1, inner_channels1 = 16, inner_channels2 = 8, input_mixer = true, linear_layer = true, residual = true, readout_nth = 1) = Model(
    [
        Block(input_channels, input_channels, inner_channels1, inner_channels2, 2, 10, 3, Flux.tanh, input_mixer, linear_layer, residual, readout_nth),
        Block(input_channels, inner_channels1, inner_channels2, output_channels, 2, 10, 3, Flux.tanh, input_mixer, linear_layer, residual, readout_nth)
    ],
    2f-2
)

end # Wavenet

end # NAM

offset(m::NAM.Wavenet.Layer) = offset(m.dilated)

offset(m::NAM.Wavenet.Block) = sum(offset, m.layers)

offset(m::NAM.Wavenet.Model) = sum(offset, m.blocks)
