conv(input_channels, output_channels=input_channels, kernel_size=1, activation = identity; dilation=1, groups=1, stride=1) = Flux.Conv((kernel_size,), input_channels=>output_channels, activation, groups=groups, dilation=dilation, stride=stride)

dilation_block(channels, maximum_dilation_exponent; kernel_size=3, activation=Flux.tanh, groups=1, dilation_base=2) = [ conv(channels, channels, kernel_size, activation, dilation=dilation_base^n) for n in 0:(maximum_dilation_exponent-1) ]
