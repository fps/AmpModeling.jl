using BenchmarkTools
using. AmpModeling

@benchmark m(x) setup=(m=AmpModeling.Wright2020(8, 16, 3, Flux.leakyrelu); x=randn(Float32, 10000, 1, 1))
