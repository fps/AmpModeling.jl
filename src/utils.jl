import WAV, Statistics, Flux, JSON

function wavload(filename, T=Float32)
    wav, fs = WAV.wavread(filename)
    wav = repeat(T.(wav), 1, 1, 1)
    wav, fs
end

function chunks(input, output, chunk_size, model_offset)
    @assert chunk_size > model_offset
    @assert size(input, 3) == 1
    @assert size(output, 3) == 1
    
    N = size(input, 1)
    starts = 1:(chunk_size-model_offset):(N-chunk_size)
    
    chunked_input = similar(input, chunk_size, size(input, 2), length(starts))
    chunked_output = similar(output, chunk_size-model_offset, size(output, 2), length(starts))
    
    for n in 1:length(starts)
        chunked_input[:, :, n] = input[(starts[n]+0):((starts[n]+0)+chunk_size-1), :, :]
        chunked_output[:, :, n] = output[(starts[n]+model_offset+0):(starts[n]+chunk_size+0-1), :, :]
    end

    chunked_input, chunked_output, starts
end

function whiten(xs)
    v = 1 / sqrt(Statistics.var(xs))
    xs .* v, v
end

function chunks(input, chunk_size, overlap)
    @assert size(input, 3) == 1
    N = size(input, 1)
    starts = 1:(chunk_size-overlap):(N-chunk_size)
    chunked_input = similar(input, chunk_size, size(input, 2), length(starts))
    for n in 1:length(starts)
        chunked_input[:, :, n] = input[starts[n]:(starts[n]+chunk_size-1), :, :]
    end

    chunked_input, starts
end

function apply_model_chunked(m, chunk_size, input)
    @assert size(input, 3) == 1
    
    model_offset = offset(m)
    output_chunk_size = chunk_size - model_offset
    
    chunked_input, starts = chunks(input, chunk_size, model_offset)

    output = similar(input, size(chunked_input, 3) * output_chunk_size, num_outputs(m), 1)
    
    for n in 0:(size(chunked_input, 3)-1)
        output[(1+(n*output_chunk_size)):((n+1)*output_chunk_size), :, :] = m(chunked_input[:,:,(n+1):(n+1)])
    end

    output
end

function normalize(input)
    input ./ maximum(abs.(input))
end

function apply_model_batched(m, input)
    output = similar(input, size(input, 1) - offset(m), num_outputs(m), size(input, 3))
    for n in 1:size(input, 3)
        output[:,:,n:n] = m(input[:,:,n:n])
    end
    output
end

function offsetadd(x1, x2)
    if size(x1, 1) < size(x2, 1)
        x1 + x2[(end-size(x1, 1)+1):end, :, :]
    else
        x2 + x1[(end-size(x2, 1)+1):end, :, :]
    end
end

export offsetadd

function valid(x, s::Integer)
    x[(end-s+1):end, :, :]
end

function valid(x, s)
    x[(end-size(s, 1)+1):end, :, :]
end

export valid

check_backward(m, input) = Flux.withgradient(m) do m; sum(m(input).^2); end

check_backward(m, input, output) = Flux.withgradient(m) do m; sum((m(input) - valid(output, input)).^2); end

function dict(activation)
    if activation == identity
        return ""
    end
    
    if activation == Flux.tanh
        return "tanh"
    end

    if activation == Flux.relu
        return "relu"
    end

    throw("Unhandled activation type")
end

function dict(l::Flux.Conv)
    @assert length(size(l.weight)) == 3
    d = Dict()

    d["type"] = "conv1d"
    d["dilation"] = l.dilation
    d["groups"] = l.groups
    d["stride"] = l.stride
    d["activation"] = dict(l.σ)
    d["kernel_size"] = [size(l.weight, 1)]
    d["weights"] = [ permutedims(l.weight, (3, 2, 1)), l.bias ]
    d["shape"] = [ nothing, nothing, size(l.weight, 3) ]

    d
end

function dict(c::Flux.Chain)
    d = Dict()

    d["layers"] = [ dict(l) for l in c ]
    d["in_shape"] = [ nothing, nothing, num_inputs(c) ]

    d
end

function rtneural(activation, channels)
    if activation == Flux.tanh
        return "RTNeural::TanhActivationT<float, $(channels)>"
    end
end

function rtneural(l::Flux.Conv)
    "RTNeural::Conv1DT<float, $(num_inputs(l)), $(num_outputs(l)), $(size(l.weight, 1)), $(l.dilation[1]), $(l.groups)>" * if l.σ == identity; ""; else; ",\n  $(rtneural(l.σ, num_outputs(l)))"; end
end

function rtneural(c::Flux.Chain)
    "RTNeural::ModelT<float, $(num_inputs(c)), $(num_outputs(c)),\n  $(reduce((x,y) -> x * ",\n  " * y, (rtneural(l) for l in c)))\n>"
end

function rtneural(prefix, c::Flux.Chain, suffix)
    prefix * " " * rtneural(c) * " " * suffix
end
