module Contracting

using ...AmpModeling

import Flux

struct Layer{T}
    conv::T
end

Flux.@layer Layer

function(m::Layer)(x)
    m.conv(x)
end

struct Block{IR, L, M}
    input_rechannel::IR
    layers::L
    mixer::M
end

Flux.@layer Block

function(m::Block)(x)
    x = m.input_rechannel(x)
    
    head = nothing

    for layer in m.layers
        x = layer(x)

        if isnothing(head)
            head = identity(x)
        else
            head = cat(valid(head, x), x, dims=2)
        end
    end
    
    m.mixer(head)
end

function Block(input_channels, output_channels, inner_channels, depth, kernel_size, activation)
    Block(
        Flux.Conv((1,), input_channels => inner_channels),
        [ Layer(Flux.Conv((kernel_size+(depth-k),),  inner_channels+(k-1) => inner_channels+k, activation, dilation=2^(k-1))) for k in 1:depth],
        Flux.Conv((1,), sum(x->inner_channels+x, 1:(depth)) => output_channels)
    )
end
    

Model(input_channels, output_channels, inner_channels, depth, kernel_size, activation) = Flux.Chain(
    Flux.Conv((kernel_size, ), input_channels=>inner_channels*2*(depth+1)),
    [ Flux.Conv((kernel_size,), inner_channels*2*(depth-k+1)=>inner_channels*2*(depth-k), activation, dilation=2^k) for k in 0:(depth-1) ]...,
    Flux.Conv((kernel_size, ), inner_channels*2=>output_channels),    
)

end # Contracting

offset(m::Contracting.Layer) = offset(m.conv)

offset(m::Contracting.Block) = sum(offset, m.layers)
