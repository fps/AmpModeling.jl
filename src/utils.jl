import WAV

function wavload(filename, T=Float32)
  wav, fs = WAV.wavread(filename)
  wav = repeat(T.(wav), 1, 1, 1)
  wav, fs
end

function chunks(input, output, chunk_size, model_offset)
  @assert size(input) == size(output)
  @assert chunk_size > model_offset
  @assert size(input, 3) == 1
  @assert size(output, 3) == 1
 
  N = size(input, 1)
  starts = 1:(chunk_size-model_offset):(N-chunk_size)

  chunked_input = similar(input, chunk_size, size(input, 2), length(starts))
  chunked_output = similar(output, chunk_size-model_offset, size(input, 2), length(starts))

  for n in 1:length(starts)
    chunked_input[:, :, n] = input[starts[n]:(starts[n]+chunk_size-1), :, :]
    chunked_output[:, :, n] = output[(starts[n]+model_offset):(starts[n]+chunk_size-1), :, :]
  end

  chunked_input, chunked_output, starts
end
