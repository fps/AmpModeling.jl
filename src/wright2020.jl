"""
        Here we try to be as close as possible to the model
        used in the Wright et. al. 2020 publication
"""
struct Wright2020{T1, T2, T3}
    dilated_layers::T1
    linear_layers::T2
    linear_mixer::T3
    residual::Bool
end

Flux.@layer Wright2020

offset(m::Wright2020) = sum(offset, m.dilated_layers)

function Wright2020(channels, depths, widths, kernel_size, dilation, activation, residual)
    @assert length(depths) == length(widths)
    num_blocks = length(depths)
    total_depth = sum(depths)
    
    dilated_layers = [ Flux.Conv((kernel_size,), (if k == 0; channels[1]; else; widths[b]; end)=>widths[b], activation, dilation=dilation^k) for b in 1:num_blocks  for k in 0:(depths[b]-1) ]

    Wright2020(dilated_layers, channels[2], residual)
end

function Wright2020(layers, output_channels, residual)
    linear = [ Flux.Conv((1,), num_outputs(l) => num_outputs(l)) for l in layers[1:(end-1)] ]
    mixer = [ Flux.Conv((1,), num_outputs(l) => output_channels) for l in layers ]
    Wright2020(layers, linear, mixer, residual)
end

function(m::Wright2020)(x)
    depth = length(m.dilated_layers)
    k = offset(m)
    lx = size(x, 1)
    lo = lx - k
    
    outs =[]
    for n in 1:depth
        out = m.dilated_layers[n](x)
        l = size(out,1)
        # outs = [outs..., (@view out[(end-lo+1):end,:,:])]
        outs = [outs..., m.linear_mixer[n](out[(end-lo+1):end, :, :])]
        if n < depth
            out = m.linear_layers[n](out)

            if m.residual
                x = x[(end-l+1):end, :, :] .+ out
            else
                x = out
            end
        end
    end 

    sum(outs)
end


"""
        Maybe grouping helps performance
"""
struct Wright2020Grouped{D, L1, L2}
    dilated_layers::D
    linear_layers::L1
    linear_mixer::L2
end

offset(m::Wright2020Grouped) = 2^length(m.dilated_layers) - 1

function Wright2020Grouped(num_dilations, width, kernel_size, activation)
    dilated_layers = [ 
        AdditiveSkipConnection(
            Flux.Conv((kernel_size,), (if k == 0; 1; else; width; end)=>width, activation, dilation=2^k)
        ) 
        for k in 0:(num_dilations-1) 
            ]
    linear_layers = [ Flux.Conv((1,), width=>width, groups=width) for k in 1:(num_dilations-1) ]
    linear_mixer = Flux.Chain(
        Flux.Conv((1,), num_dilations*width=>num_dilations, activation, groups=num_dilations),
        Flux.Conv((1,), num_dilations=>1)
    )
    Wright2020Grouped(dilated_layers, linear_layers, linear_mixer)
end

function(m::Wright2020Grouped)(x)
    depth = length(m.dilated_layers)
    k = size(x,1)-2^depth
    # outs = similar(x,k+1,0,size(x,3))
    outs = []
    for n in 1:depth
        out = m.dilated_layers[n](x)
        l = size(out,1)
        # outs = cat(outs, out[(l-k):end,:,:], dims=2)
        outs = [outs..., out[(l-k):end,:,:]]
        if n < depth
            x = m.linear_layers[n](out)
        else
            x = out
        end
    end 
    m.linear_mixer(cat(outs..., dims=2))
end

Flux.@layer Wright2020Grouped

function Wright2020Cached(dilations, width, groups, kernel_sizes, activations)
    @assert length(dilations) == length(groups) == length(kernel_sizes) == length(activations)
    depth = length(dilations)

    Flux.Chain(
        x -> (x,),
        UConv((1,), 1=>width),
        [
            # Flux.Chain(
            CSkipConv((kernel_sizes[n],), width=>width, activations[n], dilations[n], groups[n])# ,
            # UConv((1,), width=>width)
            # )
            for n in 1:(depth-1)
                ]...,
        UConv((kernel_sizes[end],), width=>width, activations[end], dilations[end], groups[end]),
        x -> cat(x..., dims=2) ,
        Flux.Conv((1,), (depth*width)=>1)
    )
end

#  function Wright2020Cached(num_dilations, dilation, width, kernel_size, activation)
#    Flux.Chain(
#      x -> (x,),
#      UConv((1,), 1=>width),
#      [
#        Flux.Chain(
#          CSkipConv((kernel_size,), width=>width, activation, dilation^d),
#          UConv((1,), width=>width)
#        )
#        for d in 0:(num_dilations-2)
#      ]...,
#      UConv((kernel_size,), width=>width, activation, dilation^(num_dilations-1)),
#      x -> cat(x..., dims=2) ,
#      Flux.Conv((1,), (num_dilations*width)=>1)
#    )
#  end

struct Ugh
    layers
end

function Ugh()
    Ugh([Flux.Conv((3,), 1=>1) for n in 1:8])
end

function(u::Ugh)(x)
    for l in u.layers
        x = l(x)
    end
    return x
end

Flux.@layer Ugh

offset(u::Ugh) = sum(offset.(u.layers))
