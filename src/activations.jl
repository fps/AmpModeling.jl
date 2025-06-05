import Flux.Zygote
import CUDA

function leakyhardtanh(x)
  if x < -1
    return 0.5f0*x-0.5f0
  end
  if x > 1
    return 0.5f0*x+0.5f0
  end
  return x
end

struct relu_aa_noise{T}
    scale::T
end

Flux.@layer relu_aa_noise trainable=()

import Random

function (r::relu_aa_noise)(x)
    noise = similar(x, size(x)...)
    Random.randn!(noise)
    x += r.scale * noise
    
    d = diff(x, dims=1)
    F = diff(5f-1 .* max.(0, x).^2, dims=1)

    F ./ d
end

offset(r::relu_aa_noise) = 1

struct relu_aa; end

# Flux.@layer relu_aa

function relu_aa_single(x0::T, x1::T) where {T}
    d = x0 - x1
    if abs(d) < 1f-10
        return 5f-1 * (max(0f0, x0) + max(0f0, x1))
    else
        return 5f-1 * (max(0f0, x0).^2f0 - max(0f0, x1).^2f0) / d
    end
end
        
function(r::relu_aa)(x)
    relu_aa_single.((@view x[2:end,:,:]), (@view x[1:(end-1),:,:]))
end

offset(l::relu_aa) = 1

struct leakyrelu_aa; end

# Flux.@layer relu_aa

function leakyrelu_aa_single(x0::T, x1::T) where {T}
    d = x0 - x1
    if abs(d) < 1f-5
        return 5f-1 * (max(0f0, x0) + max(0f0, x1) + 1f-2 * (min(0f0, x0) + min(0f0, x1)))
    else
        return 5f-1 * (max(0f0, x0).^2f0 + 1f-2 * min(0f0, x0).^2f0 - max(0f0, x1).^2f0 - 1f-2 * min(0f0, x1).^2f0) / d
    end
end
        
function(r::leakyrelu_aa)(x)
    # leakyrelu_aa_single.((x[2:end,:,:]), (x[1:(end-1),:,:]))
    leakyrelu_aa_single.((@view x[2:end,:,:]), (@view x[1:(end-1),:,:]))
end

offset(l::leakyrelu_aa) = 1

