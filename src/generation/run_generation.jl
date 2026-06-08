## run_generation.jl
##
## Generate peptide sequences from three trained model checkpoints and write
## each result set to the appropriate results/generated/ subdirectory.
##
##   GPT        → results/generated/gpt/unfiltered.csv
##   LSTM       → results/generated/lstm/unfiltered.csv
##   Finetuned  → results/generated/finetuned/unfiltered.csv
##
## Usage:
##   julia --project=. src/generation/run_generation.jl \
##       --gpt_ckpt  models/generation/gpt/gpt_ckpt.jld2     \
##       --lstm_ckpt models/generation/lstm/lstm_ckpt.jld2    \
##       --finetune_ckpt models/generation/finetuned/finetuned_model_lowlr3.jld2  \
##       [--N 40000] [--temperature 1.0] [--max_len 30] [--run_tag my_run]

include(joinpath(@__DIR__, "finetune_gpt.jl"))

using .Innisvouls
using ArgParse
using CSV
using DataFrames
using Random
using ProgressMeter

const RESULTS_GEN = normpath(joinpath(@__DIR__, "..", "..", "results", "generated"))

# ---------------------------------------------------------------------------
# Generation helper for GPT / LSTM checkpoints
# ---------------------------------------------------------------------------
function generate_from_ckpt(ckpt_path::String, MODEL;
    out_file::String,
    N::Int,
    max_len::Int,
    temperature::Float64,
    seed::Int
)
    tag = MODEL === Innisvouls.GPT ? "GPT" : "LSTM"
    println("\n" * "="^55)
    println("Generating $N sequences with $tag")
    println("Checkpoint : $ckpt_path")
    println("Output     : $out_file")
    println("="^55)

    model, _, args = Innisvouls.load_model(ckpt_path; MODEL=MODEL)
    println("  n_embed=$(args.n_embed)  n_hidden=$(args.n_hidden)  n_heads=$(args.n_heads)  n_layers=$(args.n_layers)")
    println("  seqlen=$(args.seqlen)  dropout=$(args.dropout)  lr=$(args.lr)  epochs=$(args.epochs)")
    println("  training_file=$(args.training_file)")
    Random.seed!(seed)

    sequences = String[]
    pbar = Progress(N; desc="$tag generation", enabled=SHOW_PROGRESS)
    for _ in 1:N
        raw   = Innisvouls.generate(model, "_", max_len; temperature=temperature)
        parts = filter(!isempty, split(raw, '_'))
        seq   = isempty(parts) ? "" : parts[1]
        seq   = length(seq) > max_len ? seq[1:max_len] : seq
        push!(sequences, seq)
        next!(pbar)
    end

    mkpath(dirname(out_file))
    df = DataFrame(Sequence = sequences)
    CSV.write(out_file, df)
    println("Saved $(nrow(df)) sequences → $out_file")
end

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
function parse_run_args()
    s = ArgParseSettings(description="Generate peptides from GPT, LSTM, and finetuned checkpoints")
    @add_arg_table! s begin
        "--gpt_ckpt"
            help = "GPT model checkpoint (.jld2)"
            arg_type = String
            default = "model-checkpoint-gpt.jld2"
        "--lstm_ckpt"
            help = "LSTM model checkpoint (.jld2)"
            arg_type = String
            default = "model-checkpoint-lstm.jld2"
        "--finetune_ckpt"
            help = "Finetuned GPT checkpoint (.jld2)"
            arg_type = String
            default = "finetuned_model.jld2"
        "--N"
            help = "Number of sequences to generate per model"
            arg_type = Int
            default = 250000
        "--temperature"
            help = "Sampling temperature"
            arg_type = Float64
            default = 1.0
        "--max_len"
            help = "Maximum generated sequence length"
            arg_type = Int
            default = 30
        "--seed"
            help = "Random seed for generation"
            arg_type = Int
            default = 1234
        "--run_tag"
            help = "Name stem for output CSV files (default: \"unfiltered\")"
            arg_type = String
            default = "unfiltered"
    end
    return parse_args(s)
end

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
function main_run()
    p = parse_run_args()

    N    = p["N"]
    temp = p["temperature"]
    mlen = p["max_len"]
    seed = p["seed"]
    tag  = p["run_tag"]

    generate_from_ckpt(p["gpt_ckpt"], Innisvouls.GPT;
        out_file    = joinpath(RESULTS_GEN, "gpt", "gpt_$tag.csv"),
        N=N, max_len=mlen, temperature=temp, seed=seed)

    generate_from_ckpt(p["lstm_ckpt"], Innisvouls.LSTMModel;
        out_file    = joinpath(RESULTS_GEN, "lstm", "lstm_$tag.csv"),
        N=N, max_len=mlen, temperature=temp, seed=seed)

    generate_from_checkpoint(p["finetune_ckpt"];
        out_file    = joinpath(RESULTS_GEN, "finetuned", "finetuned_$tag.csv"),
        N=N, max_len=mlen, temperature=temp, seed=seed)

    println("\nAll generation complete.")
    println("Results in: $RESULTS_GEN")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_run()
end
