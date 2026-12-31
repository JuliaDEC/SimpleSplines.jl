# Generate dark and light static PNG figures for the SimpleSplines.jl README:
#   B-spline Galerkin boundary-value problem (-u'' = f, u(0) = u(1) = 0):
#   Dirichlet B-spline basis functions, Galerkin solution, and O(h^(p+1)) convergence.
#
# Run from the repository root using the docs environment (which provides CairoMakie):
#
#   julia --startup-file=no --project=docs scripts/readme_figures.jl --results-dir results

using CairoMakie
using CairoMakie: RGBf, RGBAf
using SimpleSplines

struct ThemeSpec
    name::String
    bg::RGBf
    panel_bg::RGBf
    border::RGBf
    grid::RGBAf
    text::RGBf
    subtext::RGBf
    ref_line::RGBAf
    c1::RGBf
    c2::RGBf
    c3::RGBf
    c4::RGBf
end

const DARK_THEME = ThemeSpec(
    "dark",
    RGBf(0.051, 0.067, 0.090),        # #0D1117 GitHub Dark
    RGBf(0.075, 0.098, 0.133),        # #131922 elevated slate
    RGBf(0.165, 0.208, 0.275),        # #2A3546 card border
    RGBAf(1.0, 1.0, 1.0, 0.065),
    RGBf(0.902, 0.929, 0.953),        # #E6EDF3 primary text
    RGBf(0.580, 0.635, 0.714),        # #94A2B6 muted text
    RGBAf(0.65, 0.74, 0.86, 0.35),
    RGBf(0.984, 0.573, 0.235),        # #FB923C coral (p = 1)
    RGBf(0.655, 0.545, 0.980),        # #A78BFA violet (p = 2)
    RGBf(0.220, 0.741, 0.973),        # #38BDF8 sky cyan (p = 3)
    RGBf(0.204, 0.827, 0.600)         # #34D399 emerald (p = 4)
)

const LIGHT_THEME = ThemeSpec(
    "light",
    RGBf(1.0, 1.0, 1.0),              # #FFFFFF GitHub Light
    RGBf(0.973, 0.980, 0.988),        # #F8FAFC slate-50
    RGBf(0.847, 0.878, 0.914),        # #D8E0E9 card border
    RGBAf(0.05, 0.10, 0.20, 0.065),
    RGBf(0.059, 0.090, 0.165),        # #0F172A slate text
    RGBf(0.329, 0.392, 0.482),        # #54647B muted text
    RGBAf(0.15, 0.25, 0.40, 0.30),
    RGBf(0.918, 0.345, 0.047),        # #EA580C vermilion (p = 1)
    RGBf(0.486, 0.227, 0.929),        # #7C3AED violet (p = 2)
    RGBf(0.008, 0.518, 0.780),        # #0284C7 ocean blue (p = 3)
    RGBf(0.020, 0.588, 0.412)         # #059669 emerald (p = 4)
)

function style_axis!(ax::Axis, th::ThemeSpec)
    ax.backgroundcolor = th.panel_bg
    ax.xgridcolor = th.grid
    ax.ygridcolor = th.grid
    ax.xminorgridvisible = false
    ax.yminorgridvisible = false
    ax.topspinecolor = th.border
    ax.bottomspinecolor = th.border
    ax.leftspinecolor = th.border
    ax.rightspinecolor = th.border
    ax.spinewidth = 1.0
    ax.xlabelcolor = th.subtext
    ax.ylabelcolor = th.subtext
    ax.xticklabelcolor = th.subtext
    ax.yticklabelcolor = th.subtext
    ax.xtickcolor = th.border
    ax.ytickcolor = th.border
    ax.titlecolor = th.text
    ax.xlabelsize = 12.5
    ax.ylabelsize = 12.5
    ax.xticklabelsize = 10.5
    ax.yticklabelsize = 10.5
    ax.titlesize = 12.5
    ax.titlegap = 6
    return ax
end

function solve_bvp(ncells::Int, p::Int)
    b = BSplineBasis(UniformMesh(ncells, 0 .. 1), p, Dirichlet())
    q = SplineQuadrature(b)
    K = stiffness_matrix(q)
    f(x) = (2π)^2 * sin(2π * x) + 4.0 * π^2 * sin(π * x)
    u_exact(x) = sin(2π * x) + 4.0 * sin(π * x)
    rhs = basis_values(q, 0) * (quadrature_weights(q) .* f.(quadrature_nodes(q)))
    uhat = Matrix(K) \ rhs
    xs = collect(range(0.0, 1.0; length = 401))
    u_num = [evaluate(b, uhat, x) for x in xs]
    err = maximum(abs(u_num[i] - u_exact(xs[i])) for i in eachindex(xs))
    return (; b, uhat, xs, u_num, u_ex = u_exact.(xs), err)
end

function compute_spline_data()
    b_vis = BSplineBasis(UniformMesh(8, 0 .. 1), 3, Dirichlet())
    xs_vis = collect(range(0.0, 1.0; length = 301))
    nb = nbasis(b_vis)
    basis_curves = [[evaluate(b_vis, [k == j ? 1.0 : 0.0 for k in 1:nb], x) for x in xs_vis]
                    for j in 1:nb]

    sol_coarse = solve_bvp(6, 3)

    ncells_list = [4, 8, 16, 32, 64]
    hs = 1.0 ./ ncells_list
    degs = [1, 2, 3, 4]
    errs = Dict{Int, Vector{Float64}}()
    for p in degs
        errs[p] = [solve_bvp(nc, p).err for nc in ncells_list]
    end
    return (; xs_vis, basis_curves, sol_coarse, hs, degs, errs)
end

function render_splines(data, th::ThemeSpec, outdir::String)
    fig = Figure(size = (960, 480), backgroundcolor = th.bg,
        figure_padding = (14, 18, 12, 14))

    header = fig[1, 1:2] = GridLayout(; halign = :left)
    Label(header[1, 1], "B-Spline Finite Elements and Galerkin Convergence";
        fontsize = 16.5, font = :bold, color = th.text, halign = :left, tellwidth = false)
    Label(header[2, 1],
        "Homogeneous Dirichlet basis on [0, 1]  •  −u″ = f,  u(0) = u(1) = 0  •  O(hᵖ⁺¹) convergence";
        fontsize = 11.5, color = th.subtext, halign = :left, tellwidth = false)
    rowgap!(header, 1, 2)

    ax_b = Axis(fig[2, 1];
        title = "Cubic Dirichlet B-Spline Basis  (8 uniform cells, $(length(data.basis_curves)) functions)",
        ylabel = L"B_i^3(x)",
        limits = ((0.0, 1.0), (-0.04, 0.80)),
        xticks = [0.0, 0.25, 0.5, 0.75, 1.0],
        yticks = [0.0, 0.25, 0.5, 0.75],
        xticklabelsvisible = false
    )
    style_axis!(ax_b, th)

    palette = [th.c1, th.c2, th.c3, th.c4]
    for (j, curve) in enumerate(data.basis_curves)
        col = palette[mod1(j, length(palette))]
        lines!(ax_b, data.xs_vis, curve;
            color = RGBAf(col.r, col.g, col.b, 0.85), linewidth = 1.9)
    end

    ax_u = Axis(fig[3, 1];
        title = "Galerkin Solution  (p = 3, 6 cells, max error = $(round(data.sol_coarse.err; sigdigits = 2)))",
        xlabel = L"x", ylabel = L"u(x)",
        limits = ((0.0, 1.0), (-0.3, 4.7)),
        xticks = [0.0, 0.25, 0.5, 0.75, 1.0],
        yticks = [0.0, 2.0, 4.0]
    )
    style_axis!(ax_u, th)
    lines!(ax_u, data.sol_coarse.xs, data.sol_coarse.u_ex;
        color = th.ref_line, linestyle = :dash, linewidth = 2.0, label = "Exact")
    lines!(ax_u, data.sol_coarse.xs, data.sol_coarse.u_num;
        color = th.c3, linewidth = 2.2, label = "B-spline Galerkin")
    axislegend(ax_u; position = :rt, framevisible = false, labelcolor = th.text,
        labelsize = 10.5, padding = (4, 4, 2, 2))

    ax_c = Axis(fig[2:3, 2];
        title = "L∞ Error Convergence vs Mesh Size h",
        xlabel = L"h = 1 / N", ylabel = L"\|u_h - u\|_\infty",
        xscale = log10, yscale = log10,
        limits = ((1e-2, 0.35), (1e-10, 2.0)),
        xticks = ([1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4],
            ["1/64", "1/32", "1/16", "1/8", "1/4"]),
        yticks = ([1e-9, 1e-6, 1e-3, 1.0],
            [L"10^{-9}", L"10^{-6}", L"10^{-3}", L"10^{0}"])
    )
    style_axis!(ax_c, th)

    deg_colors = Dict(1 => th.c1, 2 => th.c2, 3 => th.c3, 4 => th.c4)
    for p in data.degs
        col = deg_colors[p]
        lines!(ax_c, data.hs, data.errs[p]; color = col, linewidth = 2.2,
            label = "p = $p  (O(h$(p + 1 == 2 ? "²" : p + 1 == 3 ? "³" : p + 1 == 4 ? "⁴" : "⁵")))")
        scatter!(ax_c, data.hs, data.errs[p]; color = col, markersize = 7.5,
            strokecolor = th.bg, strokewidth = 0.9)
        # Reference slope segment
        href = [data.hs[end], data.hs[2]]
        scale = data.errs[p][2] / (data.hs[2]^(p + 1)) * 0.45
        lines!(ax_c, href, scale .* href .^ (p + 1);
            color = RGBAf(col.r, col.g, col.b, 0.38), linestyle = :dot, linewidth = 1.2)
    end
    axislegend(ax_c; position = :rb, framevisible = false, labelcolor = th.text,
        labelsize = 11.0, padding = (6, 6, 4, 4))

    colsize!(fig.layout, 1, Relative(0.50))
    colsize!(fig.layout, 2, Relative(0.50))
    rowsize!(fig.layout, 1, Auto())
    rowgap!(fig.layout, 1, 10)
    rowgap!(fig.layout, 2, 10)
    colgap!(fig.layout, 1, 16)

    out_png = joinpath(outdir, "bspline_galerkin_$(th.name).png")
    save(out_png, fig; px_per_unit = 1.5)
    return out_png
end

function parse_args(args::Vector{String})
    results_dir = joinpath(pwd(), "results")
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--results-dir"
            i < length(args) || error("--results-dir requires a path argument")
            val = args[i + 1]
            (isempty(val) || startswith(val, "-")) &&
                error("--results-dir requires a path argument")
            results_dir = val
            i += 2
        elseif startswith(arg, "--results-dir=")
            val = String(split(arg, "="; limit = 2)[2])
            isempty(val) && error("--results-dir requires a path argument")
            results_dir = val
            i += 1
        else
            error("unknown argument: $arg")
        end
    end
    return (; results_dir)
end

function main(args::Vector{String} = ARGS)
    opts = parse_args(args)
    mkpath(opts.results_dir)
    data = compute_spline_data()
    outputs = String[]
    for th in (DARK_THEME, LIGHT_THEME)
        push!(outputs, render_splines(data, th, opts.results_dir))
    end
    return outputs
end

if abspath(PROGRAM_FILE) == @__FILE__
    for path in main()
        println("Wrote ", path, " (", round(filesize(path) / 1024; digits = 1), " KiB)")
    end
end
