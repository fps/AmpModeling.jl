# A type that circularly shifts the channel dimension

struct CircShift{S,T}
  m::S
  shift::T
end

function(c::CircShift)(x)
  circshift(c.m(x), (0, c.shift, 0))
end

num_inputs(c::CircShift) = num_inputs(c.m)

num_outputs(c::CircShift) = num_outputs(c.m)

offset(c::CircShift) = offset(c.m)
