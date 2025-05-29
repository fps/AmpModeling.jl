function leakyhardtanh(x)
  if x < -1
    return 0.5f0*x-0.5f0
  end
  if x > 1
    return 0.5f0*x+0.5f0
  end
  return x
end
