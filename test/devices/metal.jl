# The device tests of `SpectralOperator` on a real Apple GPU, in `Float32` and `Float16`, the
# real transforms of Metal.jl; Apple GPUs have no `Float64`. `runtests.jl` runs this file in the
# `metal` group, which a default run on Apple silicon includes and `Pkg.test(test_args =
# ["metal"])` selects anywhere. The tests are those of `test/helpers/spectral_device.jl`, which
# a CUDA test file can include with `CuArray` in the same way.
#
# Every device array is in `Metal.PrivateStorage` and scalar indexing is refused: on the default
# shared storage Metal.jl lets scalar indexing through, so a test there would not see it.
#
# Where `Metal.functional()` is `true` on a real Apple GPU the file runs the device tests. Where it
# is `false` the file runs no device test and records one visible skip: on a Mac without a usable
# device, and inside a sandbox, where `Metal.devices()` is empty although the hardware is present.
# The skip does not fail the run, so a step of `.github/workflows/Metal.yml` before the tests fails
# that job where Metal is not functional. On a virtualized GPU, as on the GitHub macOS runners, the
# file records a skip for JuliaGNI/GeometricSolvers.jl#34 and runs no device test.

using SimpleSplines
using Metal, Test

include("../helpers/spectral_device.jl")

# The paravirtual GPU of the GitHub macOS runners throws device exceptions at random once a process
# has run enough kernels, in kernels that pass on a real Apple GPU (JuliaGNI/GeometricSolvers.jl#34).
# The Metal device tests therefore skip on a virtualized GPU and run on a real one.
on_virtual_gpu() = Metal.functional() && Metal.MTL.is_virtual(Metal.device())

if Metal.functional() && !on_virtual_gpu()
    Metal.allowscalar(false)
    @testset "$(rpad("SpectralOperator on MtlArray",80))" begin
        test_spectral_device(x -> MtlArray{eltype(x), ndims(x), Metal.PrivateStorage}(x),
            (Float32, Float16))
    end
elseif Metal.functional()
    @test_skip on_virtual_gpu()  # JuliaGNI/GeometricSolvers.jl#34
else
    @test_skip Metal.functional()
end
