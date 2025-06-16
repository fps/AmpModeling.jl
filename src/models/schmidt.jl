include("wright2020.jl")


function Dilated(channels, num_dilations, dilation, kernel_size, activation)
    Flux.Chain(
        [ Flux.Conv((kernel_size,), channels=>channels, activation, dilation = dilation^n) for n in 0:(num_dilations-1) ]...
    )
end

function Schmidt2025Basic(in_channels, out_channels, num_dilations, dilation, num_blocks, channels, kernel_size, activation)
    Flux.Chain(
        Flux.Conv((1,), in_channels=>channels, activation),
        [
            Flux.Conv((kernel_size,), channels=>channels, activation, dilation = dilation^n)
            for n in repeat(0:(num_dilations-1), num_blocks)
                ]...,
        # [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
        Flux.Conv((1,), channels=>out_channels),
    )
end

function Schmidt2025Blocks(channels, blocks)
    Flux.Chain(
        blocks...
    )
end

function Schmidt2025Basic_aa(num_dilations, dilation, num_blocks, channels, kernel_size)
    Flux.Chain(
        Flux.Conv((1,), 1=> channels),
        [
            Flux.Chain(
                Flux.Conv((kernel_size+1,), channels=>channels, dilation = dilation^n),
                relu_aa()
            )
            for n in repeat(0:(num_dilations-1), num_blocks)
                ]...,
        # [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
        # Flux.Conv((kernel_size,), channels=>channels),
        Flux.Conv((1,), channels=>1)
    )
end

function Schmidt2025BasicResidual(num_dilations, dilation, num_blocks, num_convs, channels, group_channels, kernel_size, factored, activation)
    inout_stages = Int(log2(channels))

    Flux.Chain(
        Flux.Conv((1,), 1=> channels),
        [
            AdditiveSkipConnection(
                # AveragingSkipConnection(
                Flux.Chain(
                    [ 
                        if factored
                            Flux.Chain(
                                # Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels, 4), dilation = dilation^n),
                                Flux.Conv((kernel_size,), channels=>channels, activation, dilation = dilation^n, groups=div(channels, group_channels)),
                                Flux.Conv((1,), channels=>channels, activation)
                            )
                        else
                            Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels, group_channels), dilation = dilation^n)
                        end
                        for m in 1:num_convs
                            ]
                )
            )
            for n in repeat(0:(num_dilations-1), num_blocks)
                ]...,
        # [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
        Flux.Conv((kernel_size,), channels=>1, activation),
        Flux.Conv((1,), 1=>1),
    )
end

function Schmidt2025BasicResidualFactored(num_dilations, dilation, num_blocks, num_convs, channels, kernel_size, activation)
    inout_stages = Int(log2(channels))

    Flux.Chain(
        Flux.Conv((1,), 1=> channels),
        [
            # AdditiveSkipConnection(
            AveragingSkipConnection(
                Flux.Chain(
                    [ 
                        Flux.Conv((if m == 1; kernel_size; else; 1;end,), channels=>channels, activation, groups = if m == 1; channels; else; 1; end, dilation = dilation^n)
                        for m in 1:num_convs
                            ]
                )
            )
            for n in repeat(0:(num_dilations-1), num_blocks)
                ]...,
        # [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
        Flux.Conv((kernel_size,), channels=>1, activation),
        Flux.Conv((1,), 1=>1),
    )
end

function Schmidt2025BasicResidualCircShift(num_dilations, num_blocks, num_convs, channels, group_channels, shift, kernel_size, activation)
    inout_stages = Int(log2(channels))

    Flux.Chain(
        Flux.Conv((1,), 1=> channels),
        [
            # AdditiveSkipConnection(
            AveragingSkipConnection(
                Flux.Chain(
                    [ 
                        CircShift(
                            Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels, group_channels), dilation = 2^n),
                            shift
                        )
                        for m in 1:num_convs
                            ]
                )
            )
            for n in repeat(0:(num_dilations-1), num_blocks)
                ]...,
        [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
        Flux.Conv((1,), 1=>1),
    )
end

function Schmidt2025BasicNConv(num_dilations, num_convs, channels, kernel_size, activation)
    inout_stages = Int(log2(channels))

    Flux.Chain(
        Flux.Conv((1,), 1=> channels),
        [
            Flux.Chain(
                Flux.Conv((kernel_size,), channels=>channels, activation, dilation = 2^d),
                Flux.Chain([ 
                    Flux.Conv((kernel_size,), channels=>channels, activation) 
                    for c in 1:num_convs
                        ]...)
            )
            for d in 0:(num_dilations-1)
                ]...,
        [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
        Flux.Conv((1,), 1=>1),
    )
end

function Schmidt2025ResidualNConv(num_dilations, num_convs, channels, kernel_size, activation)
    inout_stages = Int(log2(channels))

    Flux.Chain(
        Flux.Conv((1,), 1=> channels),
        [
            AdditiveSkipConnection(
                Flux.Chain(
                    [ 
                        Flux.Conv((kernel_size,), channels=>channels, activation, dilation=2^d) 
                        for c in 0:(num_convs-1)
                            ]...
                                )
            )
            for d in 0:(num_dilations-1)
                ]...,
        [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
        Flux.Conv((1,), 1=>1),
    )
end

function Schmidt2025GroupedResidualNConv(num_dilations, num_convs, channels, group_channels, kernel_size, activation)
    inout_stages = Int(log2(channels))

    Flux.Chain(
        Flux.Conv((1,), 1=> channels),
        [
            AdditiveSkipConnection(
                Flux.Chain(
                    Flux.Conv((kernel_size,), channels=>channels, activation, groups=div(channels, group_channels), dilation = 2^d),
                    [ 
                        Flux.Conv((kernel_size,), channels=>channels, activation, dilation=2^d) 
                        for c in 1:num_convs
                            ]...
                                )
            )
            for d in 0:(num_dilations-1)
                ]...,
        [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
        Flux.Conv((1,), 1=>1),
    )
end

function Schmidt2025(num_dilations, num_convs, channels, channels_per_group, kernel_size, activation)
    inout_stages = Int(log2(channels))

    Flux.Chain(
        Flux.Conv((1,), 1=> channels),
        [
            AdditiveSkipConnection(
                Flux.Chain(
                    Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels,channels_per_group), dilation = 2^n),
                    Flux.Conv((1,), channels=>channels, activation),
                    [
                        Flux.Chain(
                            Flux.Conv((kernel_size,), channels=>channels, activation, groups = div(channels,channels_per_group)),
                            Flux.Conv((1,), channels=>channels, activation)
                        )
                        for k in 1:num_convs
                            ]...
                                )
            )
            for n in 0:(num_dilations-1)
                ]...,
        [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
        Flux.Conv((1,), 1=>1),
    )
end

function Schmidt2025Concatenative(num_dilations, channels, kernel_size, activation)
    inout_stages = Int(log2(channels))

    Flux.Chain(
        Flux.Conv((1,), 1=> channels),
        [
            ConcatenativeSkipConnection(
                Flux.Chain(
                    Flux.Conv((kernel_size,), (n*channels)=>(n*channels), activation, dilation = 2^n),
                    Flux.Conv((kernel_size,), (n*channels)=>channels, activation),
                )
            )
            for n in 1:num_dilations
                ]...,
        Flux.Conv((kernel_size,), (num_dilations+1)*channels=>channels, activation),
        [ Flux.Conv((kernel_size,), 2^(n+1)=>2^n, activation) for n in (inout_stages-1):-1:0 ]...,
        Flux.Conv((1,), 1=>1),
    )
end

