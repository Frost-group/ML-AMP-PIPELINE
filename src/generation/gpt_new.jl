## Originally from: https://raw.githubusercontent.com/FluxML/model-zoo/refs/heads/master/text/nanogpt/gpt.jl
# Andrej Karpathy's nanoGPT implemented in Flux by Dan Stahlke (?)

## Train standalone GPT and LSTM models and save model checkpoints 
## to the appropriate models/generation/ subdirectory.
##
##   GPT        → models/generation/gpt/gpt_ckpt.jld2
##   LSTM       → models/generation/lstm/lstm_ckpt.jld2
##   Finetuned  → models/generation/finetuned/finetuned_model_lowlr3.jld2
##
## Usage GPT training:
##   julia --project=. src/generation/gpt_new.jl \
##       --training_file "~/ML-AMP-PIPELINE/data/databases/dbaasp/processed/DBAASP<30.txt"     \
##       --train  \
##       --model gpt  \
##       --ckpt_name models/generation/gpt/gpt_ckpt.jld2  \
##       --epochs 300 \

## all hyperparameters are specified in the Args structure line 93
## which can be adjusted accordingly. 

## GPT hyperparameters used: embedding dimension of 64, hidden dimension of 256, sequence length of 32, batch
## size of 256, qk_dim = 16, v_dim = 16, n_layers =4, learning rate of 1 x 10-3, dropout of 0.1, and a 90:10 train-test split. Training employed early
## stopping with a patience of 5 epochs

## GPT hyperparameters used were the same except n_layers =2

module Innisvouls

using JLD2 #for model saving/loading
using CUDA, cuDNN #GPU acceleration

#Machine Learning Framework
using Flux
using MLUtils
using NNlib

#Utilities
using Random
using Statistics
using StatsBase
using ProgressMeter
using Logging

#Data analysis and visualization
using DataFrames
using Dates
using Plots
gr(show = false)
default(show = false)
using CSV

const VALID_AAS = Set("ACDEFGHIKLMNPQRSTVWY")

device = Flux.get_device()

# include("perplexity.jl")

# ==Project Structure==
const RESULTS_ROOT       = normpath(joinpath(@__DIR__, "..", "..", "results"))

const TRAINING_DIR       = joinpath(RESULTS_ROOT, "training")

const LOG_DIR_GPT        = joinpath(TRAINING_DIR, "log_gpt")
const LOG_DIR_LSTM       = joinpath(TRAINING_DIR, "log_lstm")

const ANALYSIS_DIR_GPT   = joinpath(TRAINING_DIR, "analysis_gpt")
const ANALYSIS_DIR_LSTM  = joinpath(TRAINING_DIR, "analysis_lstm")

const DEBUG_INPUTS_DIR   = joinpath(TRAINING_DIR, "debug_inputs")

const GENERATED_DIR_GPT  = joinpath(RESULTS_ROOT, "generated", "gpt")
const GENERATED_DIR_LSTM = joinpath(RESULTS_ROOT, "generated", "lstm")

# === Helper Functions ===
get_model_tag(MODEL) =    
    MODEL === GPT       ? "gpt"  :
    MODEL === LSTMModel ? "lstm" :
    lowercase(String(nameof(MODEL)))

get_log_dir(MODEL) =
    MODEL === GPT       ? LOG_DIR_GPT      :
    MODEL === LSTMModel ? LOG_DIR_LSTM     :
    joinpath(TRAINING_DIR, "log_" * get_model_tag(MODEL))

get_analysis_dir(MODEL) =
    MODEL === GPT       ? ANALYSIS_DIR_GPT :
    MODEL === LSTMModel ? ANALYSIS_DIR_LSTM :
    joinpath(TRAINING_DIR, "analysis_" * get_model_tag(MODEL))

get_generated_dir(MODEL) =
    MODEL === GPT       ? GENERATED_DIR_GPT  :
    MODEL === LSTMModel ? GENERATED_DIR_LSTM  :
    joinpath(RESULTS_ROOT, "generated", get_model_tag(MODEL))

include("interface.jl")

# ===== Hyperparameter Configuration =====
# With these options, each epoch takes 20 seconds on an Apple M1 (CPU)
Base.@kwdef mutable struct Args
    training_file::String = "/Users/lucreziapolloni/MLCode/ML-AMP-PIPELINE/data/databases/dbaasp/processed/DBAASP<30.txt" # Path to input file for training
    n_embed::Int = 64          # Length of latent vector
    n_hidden::Int = 256        # Hidden dim for MLP layer
    n_heads::Int = 4           # Number of attention heads
    qk_dim::Int = 16           # Attn query/key size, typically n_embed / n_heads
    v_dim::Int = 16          # Attn value size, typically n_embed / n_heads
    n_layers::Int = 2          # Number of attention/MLP layers
    seqlen::Int = 32           # Context length
    batchsz::Int = 256         # Number of sequences in each batch
    dropout::Float32 = 0.1    # Dropout fraction during training
    testpercent::Float64 = 0.1 # Percent of corpus examples to use for testing
    lr::Float64 = 1e-3         # Learning rate
    epochs::Int = 300          # Number of epochs
    use_early_stopping::Bool = true
    early_stopping_patience::Int = 5
end

struct GPTBlock
    layernorm1::LayerNorm
    mha::MultiHeadAttention
    mlp::Chain
end

Flux.@layer GPTBlock

function GPTBlock(; n_embed, n_hidden, qk_dim, v_dim, n_heads, dropout)
    GPTBlock(
        LayerNorm(n_embed),
        MultiHeadAttention(n_embed => (qk_dim, v_dim) => n_embed; nheads=n_heads, dropout_prob=dropout),
        Chain(
            LayerNorm(n_embed),
            Dense(n_embed => n_hidden, gelu),
            Dense(n_hidden => n_embed),
            Dropout(dropout)
        ),
    )
end

function (m::GPTBlock)(x)
    y, α = m.mha(m.layernorm1(x); mask=NNlib.make_causal_mask(x))
    x += y
    x += m.mlp(x)
    return x
end

# === GPT Model ===
struct GPT
    alphabet::Vector{Char}
    tok_embed::Embedding
    pos_embed::Embedding
    dropout::Dropout
    blocks::Vector{GPTBlock}
    layernorm1::LayerNorm
    output_layer::Dense
end

Flux.@layer GPT

function GPT(args::Args, alphabet::AbstractVector{Char})
    N = length(alphabet)
    GPT(
        alphabet,
        Embedding(N => args.n_embed),
        Embedding(args.seqlen => args.n_embed),
        Dropout(args.dropout),
        map(_ -> GPTBlock(
            n_embed  = args.n_embed,
            n_hidden = args.n_hidden,
            qk_dim   = args.qk_dim,
            v_dim    = args.v_dim,
            n_heads  = args.n_heads,
            dropout  = args.dropout), 1:args.n_layers),
        LayerNorm(args.n_embed),
        Dense(args.n_embed => N),
    )
end

function (m::GPT)(tokens)
    T, B = size(tokens)
    te = m.tok_embed(tokens)
    pe = m.pos_embed(1:T)
    x = m.dropout(te .+ pe)
    for blk in m.blocks
        x = blk(x)
    end
    x = m.layernorm1(x)
    x = m.output_layer(x)
    return x
end

# ===== LSTM MODEL =====
### Keep it old skool : LSTM ###
# We create the RNN with two Flux LSTM layers and an output layer of the size of the alphabet:
struct LSTMModel
    alphabet::Vector{Char}
    model::Chain
end

Flux.@layer LSTMModel

function LSTMModel(args::Args, alphabet::AbstractVector{Char})
    N = length(alphabet)
    layers = Any[Embedding(N => args.n_embed)]
    if args.n_layers >= 1
        push!(layers, LSTM(args.n_embed => args.n_hidden))
        for _ in 2:args.n_layers
            push!(layers, LSTM(args.n_hidden => args.n_hidden))
        end
    end

    push!(layers, Dense(args.n_hidden => N))

    model = Chain(layers...)
    return LSTMModel(alphabet, model)
end

function (m::LSTMModel)(x)
    return m.model(x)
end

# === MODEL UTILITY FUNCTIONS ===
# Infer args.seqlen from the given model.
context_length(m::GPT) = size(m.pos_embed.weight, 2)
context_length(m::LSTMModel) = 1  # LSTM doesn't need a fixed context length

# Use the model to generate some text.
function generate(model, prompt, outlen; temperature=1.0)
    seqlen = context_length(model)
    if isempty(prompt)
        prompt = "_"
    end
    x = map(c -> findfirst(==(c), model.alphabet)::Int64, collect(prompt))
    while length(x) < outlen
        if model isa GPT
            tail = x[max(1, end-seqlen+1):end]
            tail = reshape(tail, length(tail), 1)
        else  # LSTM case
            tail = reshape(x[end:end], 1, 1)  # LSTM only needs the last token
        end
        y = model(tail |> device) |> cpu
        y /= temperature  # scale logits with temperature
        p = softmax(y[:,end,1]) # softmax for logits -> normalised probabilities
        j = sample(1:length(model.alphabet), Weights(p))
        push!(x, j)
    end
    String(map(j -> model.alphabet[j], x))
end

# ----------------------------
# FASTA detection
# ----------------------------
function detect_fasta(path::String)
    first_nonempty = nothing
    open(path) do io
        for line in eachline(io)
            line = strip(line)
            isempty(line) && continue
            first_nonempty = line
            break
        end
    end
    return first_nonempty !== nothing && startswith(first_nonempty, ">")
end

# ----------------------------
# Load Training File (plain text or FASTA), join with "_"
#  ----------------------------
function load_file(path::String; max_len::Union{Int,Nothing}=100)
    sequences = String[]
    n_bad = 0
    n_empty = 0
    is_fasta = detect_fasta(path)

    open(path) do io
        if is_fasta
            current_seq = ""
            current_valid = true
            for line in eachline(io)
                line = strip(line)
                isempty(line) && continue
                if startswith(line, ">")
                    if !isempty(current_seq) && current_valid
                        if max_len === nothing || length(current_seq) <= max_len
                            push!(sequences, current_seq)
                        end
                    end
                    current_seq = ""
                    current_valid = true
                else
                    seqline = strip(replace(uppercase(line), "\r" => ""))
                    if all(c -> c in VALID_AAS, seqline)
                        current_seq *= seqline
                    else
                        current_valid = false
                    end
                end
            end
            if !isempty(current_seq) && current_valid
                if max_len === nothing || length(current_seq) <= max_len
                    push!(sequences, current_seq)
                end
            end
        else
            for line in eachline(io)
                seq = strip(replace(uppercase(line), "\r" => ""))
                isempty(seq) && (n_empty += 1; continue)
                (seq == "SEQUENCE" || startswith(seq, "#")) && continue

                if !all(c -> c in VALID_AAS, seq)
                    n_bad += 1
                    continue
                end
                if max_len !== nothing && length(seq) > max_len
                    continue
                end
                push!(sequences, seq)
            end
        end
    end

    println("Loaded $(length(sequences)) sequences" *
            (max_len === nothing ? "" : " (filtered to length ≤ $max_len)"))
    println("Skipped: $n_bad invalid sequences, $n_empty empty lines")
    return join(sequences, "_") * "_"
end

# ===== Data Loading and Processing =====
# Load data from input file, and partition into training and testing subsets.
function getdata(text::String, args::Args, alphabet::Union{Vector{Char},Nothing}=nothing)
    text = replace(text, r"\r?\n" => "_")

    if alphabet === nothing
        alphabet = sort(unique(collect(text)))
    else
        alphabet = unique(collect(alphabet))
    end
    '_' in alphabet || push!(alphabet, '_')
    alphabet = unique(alphabet)

    stop = '_'
    B = (length(text) - 1) ÷ args.seqlen
    chars = collect(text)

    xchars = reshape(chars[1:B*args.seqlen], args.seqlen, B)
    ychars = reshape(chars[2:B*args.seqlen+1], args.seqlen, B)

    xchars = vcat(fill(stop, 1, size(xchars, 2)), xchars[1:end-1, :])

    Xs = map(c -> Int32(findfirst(==(c), alphabet)), xchars)
    Ys = Flux.onehotbatch(ychars, alphabet)

    numbatch = size(Xs, 2)
    split = floor(Int, (1-args.testpercent) * numbatch)

    trainX, trainY = Xs[:,1:split],       Ys[:,:,1:split]
    testX,  testY =  Xs[:,(split+1):end], Ys[:,:,(split+1):end]

    return alphabet, trainX, trainY, testX, testY
end

function dataset_loss(model, X, Y; batchsize=128)
    loader = MLUtils.DataLoader((X, Y), batchsize=batchsize, shuffle=false)

    total_loss = 0.0
    total_items = 0

    testmode!(model)
    for (x, y) in loader
        l = Flux.logitcrossentropy(model(x), y)
        bsz = size(x, 2)
        total_loss += Float64(l) * bsz
        total_items += bsz
    end

    return total_loss / total_items
end
# === Decoding Utilities ===
#Functions to check model inputs/outputs
function decode_tokens(alphabet::Vector{Char}, tokens)
    return String([alphabet[Int(t)] for t in tokens])
end

function decode_column(alphabet::Vector{Char}, xs::AbstractMatrix{<:Integer}, col::Int)
    return decode_tokens(alphabet, view(xs, :, col))
end

function decode_targets(alphabet::Vector{Char}, ys, col::Int)
    vocab, T, B = size(ys)
    @assert vocab == length(alphabet)
    @assert 1 <= col <= B

    idxs = Vector{Int}(undef, T)
    for t in 1:T
        y_t = view(ys, :, t, col)
        idxs[t] = Flux.onecold(y_t)
    end
    return decode_tokens(alphabet, idxs)
end


# === VISUALIZATION & LOGGING ===
function save_input_visualization(alphabet, xs, ys; run_label, outdir=DEBUG_INPUTS_DIR)
    mkpath(outdir)
    path = joinpath(outdir, "inputs_$(run_label).txt")

    # visualise the first sequence in the batch
    x_str = decode_column(alphabet, xs, 1)
    y_str = decode_targets(alphabet, ys, 1)

    open(path, "w") do io
        println(io, "# Raw input / target snapshot")
        println(io, "Run label: $run_label")
        println(io)
        println(io, "Input sequence (X, col 1):")
        println(io, x_str)
        println(io)
        println(io, "Target sequence (Y, col 1):")
        println(io, y_str)
        println(io)
        println(io, "(These are exactly the tensors fed into the model.)")
    end

    println("Saved input visualization → $path")
end
# Log prediction dynamics for a probe batch at a given epoch
function log_prediction_dynamics(model, alphabet, probe_tokens, probe_labels, epoch;
                                 run_label, outdir=joinpath(TRAINING_DIR, "prediction_dynamics"), k::Int=5)
    mkpath(outdir)
    path = joinpath(outdir, "pred_dyn_$(run_label)_epoch$(epoch).txt")

    # Run model on probe batch (keep it on CPU for simplicity)
    logits = model(probe_tokens) |> cpu   # (vocab, T, B)

    vocab, T, B = size(logits)
    @assert B ≥ 1

    # Decode ground truth and predicted sequences for first sequence in batch
    gt_str = decode_targets(alphabet, probe_labels, 1)
    pred_idxs = Vector{Int}(undef, T)
    for t in 1:T
        # argmax over vocab for timestep t, sequence 1
        logit_t = view(logits, :, t, 1)
        pred_idxs[t] = argmax(logit_t)
    end
    pred_str = decode_tokens(alphabet, pred_idxs)

    # Top-k distribution for the *last* position (gives intuition about confidence)
    last_t = T
    probs_last = softmax(view(logits, :, last_t, 1))
    topk = partialsortperm(probs_last, 1:k; rev=true)

    open(path, "w") do io
        println(io, "# Prediction dynamics snapshot")
        println(io, "Run label: $run_label")
        println(io, "Epoch: $epoch")
        println(io)
        println(io, "Ground truth sequence (col 1):")
        println(io, gt_str)
        println(io)
        println(io, "Predicted (argmax) sequence:")
        println(io, pred_str)
        println(io)
        println(io, "Top-$k probs at last timestep (t = $last_t):")
        for idx in topk
            println(io, "  $(alphabet[idx]) → $(round(probs_last[idx], digits=3))")
        end
    end

    println("Saved prediction dynamics → $path")
end

# === Training Curve Analysis === 
# Parse the "TrainingCurve epoch test_loss train_loss" lines from a log file
function load_training_curve(path::AbstractString)
    epochs     = Int[]
    train_loss = Float64[]
    test_loss  = Float64[]
    train_perplex = Float64[]
    test_perplex  = Float64[]
    
    for line in eachline(path)
        occursin("TrainingCurve", line) || continue

        parts = split(strip(line))
        idx   = findfirst(==("TrainingCurve"), parts)

        push!(epochs,     parse(Int,     parts[idx + 1]))
        push!(test_loss,  parse(Float64, parts[idx + 2]))
        push!(train_loss, parse(Float64, parts[idx + 3]))
        push!(test_perplex,  parse(Float64, parts[idx + 4]))
        push!(train_perplex, parse(Float64, parts[idx + 5]))
    end

    return DataFrame(epoch = epochs,
                     train_loss = train_loss,
                     test_loss = test_loss, 
                     train_perplex = train_perplex,
                     test_perplex = test_perplex)
end

#Apply limits for plots (loss and perplexity) 
function apply_axis_limits!(p_train, p_test, p_train_perp, p_test_perp, dfs::Vector)
    train_loss_vals = Float64[]
    test_loss_vals  = Float64[]
    train_perp_vals = Float64[]
    test_perp_vals  = Float64[]
    all_epochs      = Int[]

    for df in dfs
        append!(train_loss_vals, df.train_loss)
        append!(test_loss_vals,  df.test_loss)
        append!(train_perp_vals, df.train_perplex)
        append!(test_perp_vals,  df.test_perplex)
        append!(all_epochs,      df.epoch)
    end

    maxepoch = maximum(all_epochs)
    max_train_loss = maximum(train_loss_vals)
    max_test_loss  = maximum(test_loss_vals)
    max_train_perp = maximum(train_perp_vals)
    max_test_perp  = maximum(test_perp_vals)

    #Loss axis
    xlims!(p_train, 0, maxepoch)
    ylims!(p_train, 0, max_train_loss + 0.1)

    xlims!(p_test, 0, maxepoch)
    ylims!(p_test, 0, max_test_loss + 0.1)

    #Perplexity axis
    xlims!(p_train_perp, 0, maxepoch)
    ylims!(p_train_perp, 0, max_train_perp + 0.1)

    xlims!(p_test_perp, 0, maxepoch)
    ylims!(p_test_perp, 0, max_test_perp + 0.1)
end

# Analyze a single training run: loss + perplexity plot + markdown report
function analyze_training_run(input_file::AbstractString, run_label::AbstractString, analysis_dir::AbstractString = "analysis")
    df = load_training_curve(input_file)
    println("")
    println("Loaded ", nrow(df), " epochs from $input_file.")

    # Create output folder
    outdir = analysis_dir
    mkpath(outdir)

    prefix   = joinpath(outdir, run_label)
    loss_png_path = prefix * "_loss_plot.png"
    perp_png_path = prefix * "_perplexity_plot.png"

    # Plot train vs test loss
    p_loss = plot(df.epoch, df.train_loss;
             label    = "Train Loss",
             xlabel   = "Epoch",
             ylabel   = "Loss",
             title    = "Training vs Test Loss",
             linewidth = 2)

    plot!(p_loss, df.epoch, df.test_loss;
          label     = "Test Loss",
          linewidth = 2)

    maxloss  = maximum(vcat(df.train_loss, df.test_loss))
    maxepoch = maximum(df.epoch)
    ylims!(p_loss, 0, maxloss + 0.1)
    xlims!(p_loss, 0, maxepoch)

    savefig(p_loss, loss_png_path)
    closeall()
    println("Saved plot → $loss_png_path")

    p_perp = plot(df.epoch, df.train_perplex;
             label    = "Train Perplexity",
             xlabel   = "Epoch",
             ylabel   = "Perplexity",
             title    = "Training vs Test Perplexity",
             linewidth = 2)

    plot!(p_perp, df.epoch, df.test_perplex;
          label     = "Test Perplexity",
          linewidth = 2)

    maxperp  = maximum(vcat(df.train_perplex, df.test_perplex))
    xlims!(p_perp, 0, maxepoch)
    ylims!(p_perp, 0, maxperp + 0.1)

    savefig(p_perp, perp_png_path)
    closeall()
    println("Saved perplexity plot → $perp_png_path")
    
    # Save markdown report
    md_path = prefix * "_report.md"

    open(md_path, "w") do io
        println(io, "# Training Run Report")
        println(io)

        ts = Dates.format(now(), dateformat"yyyy-mm-dd HH:MM")
        println(io, "Generated on: **$ts**")
        println(io)
        println(io, "Input file: `$input_file`")
        println(io, "Run label: `$run_label`")
        println(io)

        println(io, "## Summary")
        println(io)

        final_row = df[end, :]

        println(io, "- Final epoch: $(final_row.epoch)")
        println(io, "- Final train loss: $(round(final_row.train_loss, digits=4))")
        println(io, "- Final test loss: $(round(final_row.test_loss, digits=4))")
        println(io, "- Final train perplexity: $(round(final_row.train_perplex, digits=4))")
        println(io, "- Final test perplexity: $(round(final_row.test_perplex, digits=4))")    
        println(io)

        #lowest test, train loss
        best_idx_test = argmin(df.test_loss)
        println(io, "- Best test loss: $(round(df.test_loss[best_idx_test], digits=4))")
        println(io, "  at epoch $(df.epoch[best_idx_test])")
        println(io)

        best_idx_train = argmin(df.train_loss)
        println(io, "- Best train loss: $(round(df.train_loss[best_idx_train], digits=4))")
        println(io, " at epoch $(df.epoch[best_idx_train])")
        println(io)

        #lowest test, train perplexity
        best_idx_perp_test = argmin(df.test_perplex)
        println(io, "- Best test perplexity: $(round(df.test_perplex[best_idx_perp_test], digits=4))")
        println(io, "  at epoch $(df.epoch[best_idx_perp_test])")
        println(io)

        best_idx_perp_train = argmin(df.train_perplex)
        println(io, "- Best train perplexity: $(round(df.train_perplex[best_idx_perp_train], digits=4))")
        println(io, " at epoch $(df.epoch[best_idx_perp_train])")
        println(io)

        println(io, "## Loss & Perplexity Plots")
        println(io, "- Loss plot: `$loss_png_path`")
        println(io, "- Perplexity plot: `$perp_png_path`")
    end

    println("Saved report → $md_path")
end

# Generic sweep plot: loss + perplexity 
function plot_sweep_comparison(log_files::Vector{String}, labels::Vector{String};
                               tag::AbstractString, out_prefix::AbstractString = "analysis/$(tag)_comparison", MODEL=GPT)
    
    @assert length(log_files) == length(labels)

    model_tag = get_model_tag(MODEL)
    analysis_dir = get_analysis_dir(MODEL)
    mkpath(analysis_dir)

    out_prefix = joinpath(analysis_dir, "$(tag)_$(model_tag)_comparison")

    # Train loss comparison
    p_train = plot(title  = "Train Loss vs Epochs ($(tag) sweep)",
                   xlabel = "Epoch",
                   ylabel = "Train Loss")

    # Test loss comparison
    p_test = plot(title  = "Test Loss vs Epochs ($(tag) sweep)",
                  xlabel = "Epoch",
                  ylabel = "Test Loss")

    # Train perplexity comparison
    p_train_perp = plot(title  = "Train Perplexity vs Epochs ($(tag) sweep)",
                        xlabel = "Epoch",
                        ylabel = "Train Perplexity")

    # Test perplexity comparison
    p_test_perp = plot(title  = "Test Perplexity vs Epochs ($(tag) sweep)",
                       xlabel = "Epoch",
                       ylabel = "Test Perplexity")

    for (file, label) in zip(log_files, labels)
        df = load_training_curve(file)

        plot!(p_train, df.epoch, df.train_loss;
              label = label,
              linewidth = 2.5)

        plot!(p_test, df.epoch, df.test_loss;
              label = label,
              linewidth = 2.5)

        plot!(p_train_perp, df.epoch, df.train_perplex;
              label = label,
              linewidth = 2.5)

        plot!(p_test_perp, df.epoch, df.test_perplex;
              label = label,
              linewidth = 2)
    end

    # Collect all dfs
    dfs = [load_training_curve(file) for file in log_files]
    apply_axis_limits!(p_train, p_test, p_train_perp, p_test_perp, dfs)

    train_loss_png = out_prefix * "_train_loss.png"
    test_loss_png  = out_prefix * "_test_loss.png"
    train_perp_png = out_prefix * "_train_perplexity.png"
    test_perp_png  = out_prefix * "_test_perplexity.png"

    savefig(p_train,      train_loss_png)
    savefig(p_test,       test_loss_png)
    savefig(p_train_perp, train_perp_png)
    savefig(p_test_perp,  test_perp_png)
    closeall()
    println("Saved $(tag) sweep train loss plot       → $train_loss_png")
    println("Saved $(tag) sweep test loss plot        → $test_loss_png")
    println("Saved $(tag) sweep train perplexity plot → $train_perp_png")
    println("Saved $(tag) sweep test perplexity plot  → $test_perp_png")
end

# Train function with per-run log file names
# verbose=false suppresses all per-epoch console output (used by grid search)
function train(MODEL=GPT; seed::Union{Nothing,Int}=nothing, verbose::Bool=true, ckpt_name::String="model-checkpoint.jld2", kws...)
    if seed !== nothing
        Random.seed!(seed)
        CUDA.functional() && CUDA.seed!(seed)
    end

    args = Args(; kws...)
    
    model_tag = get_model_tag(MODEL)
    run_label = "$(model_tag)_lr_$(args.lr)_nembed$(args.n_embed)_nhidden$(args.n_hidden)_nlayers$(args.n_layers)_batch$(args.batchsz)_dropout$(args.dropout)"
    
    log_dir = get_log_dir(MODEL)
    mkpath(log_dir)
    log_file = joinpath(log_dir, "train_$(run_label).dat")

    # Open log file ONCE, keep it open through training
    io = open(log_file, "w")

    if verbose
        @info "Training on $device"
        @info "Overriding Hyperparameters: " * join(["$k=$v" for (k,v) in pairs(kws)], ", ")
        @info "Logging training curve to $log_file"
    end

    text = load_file(args.training_file; max_len=args.seqlen)
    alphabet, trainX, trainY, testX, testY = getdata(text, args)

    trainX, trainY, testX, testY = device.((trainX, trainY, testX, testY))

    probe_tokens = testX[:, 1:1]
    probe_labels = testY[:, :, 1:1]

    if verbose
        save_input_visualization(alphabet, cpu(probe_tokens), cpu(probe_labels); run_label=run_label)
        @info "Alphabet size: $(length(alphabet))"
        @info "Training size: $(size(trainX, 2)) sequences."
        @info "Testing  size: $(size(testX,  2)) sequences."
    end

    loader = MLUtils.DataLoader((trainX, trainY), batchsize=args.batchsz, shuffle=true)

    model = MODEL(args, alphabet) |> device
    if verbose
        @info "Number of params: $(sum(length, Flux.params(model)))"
    end
  
    function loss(m, xs, ys)
        Flux.logitcrossentropy(m(xs), ys)
    end

    opt_state = Flux.setup(Adam(args.lr), model)

    test_loss = NaN
    train_loss = NaN

    val_loss_ref = Ref{Float64}(Inf)
    val_metric() = val_loss_ref[]

    best_test_loss = Inf
    best_epoch     = 0

    es = args.use_early_stopping ? Flux.early_stopping(
        val_metric,
        args.early_stopping_patience;
        init_score = Inf
    ) : nothing

    for epoch = 1:args.epochs
        if verbose
            @info "Training, epoch $(epoch) / $(args.epochs)"
        end

        trainmode!(model)

        if verbose
            @showprogress for (x,y) in loader
                grad = Flux.gradient(model) do m
                    loss(m, x, y)
                end
                Flux.update!(opt_state, model, grad[1])
            end
        else
            for (x,y) in loader
                grad = Flux.gradient(model) do m
                    loss(m, x, y)
                end
                Flux.update!(opt_state, model, grad[1])
            end
        end

        testmode!(model)

        eval_batchsz = 128
        test_loss  = dataset_loss(model, testX,  testY; batchsize=eval_batchsz)
        train_loss = dataset_loss(model, trainX, trainY; batchsize=eval_batchsz)

        val_loss_ref[] = test_loss

        test_perplex  = exp(test_loss)
        train_perplex = exp(train_loss)

        println(io, "TrainingCurve $(epoch) $test_loss $train_loss $test_perplex $train_perplex")
        flush(io)

        if args.use_early_stopping && es()
            if verbose
                @info "Early stopping at epoch $epoch with test_loss = $(test_loss)"
            end
            break
        end

        if test_loss < best_test_loss
            best_test_loss = test_loss
            best_epoch     = epoch

            jldsave(ckpt_name,
                model_state = Flux.state(model |> cpu),
                opt_state   = opt_state,
                alphabet    = alphabet,
                args        = args,
                best_epoch  = best_epoch,
            )
        end

        if verbose
            println("Epoch $(epoch): test_loss=$test_loss, train_loss=$train_loss, test_perplex=$test_perplex, train_perplex=$train_perplex")

            @show generate(model, "_", 80, temperature=10.0)
            @show generate(model, "_", 80, temperature=5.0)
            @show generate(model, "_", 80, temperature=2.0)
            @show generate(model, "_", 80, temperature=1.0)
            @show generate(model, "_", 80, temperature=0.5)
            @show generate(model, "_", 80, temperature=0.1)

        else
            println("  epoch $(lpad(epoch,3)) | test=$(round(test_loss,digits=4)) | train=$(round(train_loss,digits=4))")
        end 
    end

    close(io)

    analysis_dir = get_analysis_dir(MODEL)
    analyze_training_run(log_file, run_label, analysis_dir)

    return args, model, test_loss, train_loss, log_file
end

#Generic Hyperparameter sweep
"""
    sweep_hparam(hyper::Symbol, values; MODEL=GPT, tag=String(hyper), kws...)

Generic hyperparameter sweep.

Example:
    Innisvouls.sweep_hparam(:lr, [1e-3, 2e-3, 3e-3];
                            n_embed=96, n_hidden=384, epochs=500)
"""

function sweep_hparam(hyper::Symbol, values; MODEL=GPT, tag::AbstractString=String(hyper), kws...)
    log_files = String[]
    labels    = String[]

    for v in values
        println("\n==============================")
        println("Training with $(hyper) = $v")
        println("==============================\n")

        # Build NamedTuple of keyword args: existing kws + (hyper => v)
        nt = (; kws..., (hyper => v),)

        args, model, test_loss, train_loss, log_file = train(MODEL; nt...)

        push!(log_files, log_file)
        push!(labels, "$(hyper)=$(v)")
    end

    plot_sweep_comparison(log_files, labels; tag=tag, MODEL=MODEL)
end

function sweep_nembed(nembeds;
                      MODEL=GPT,
                      n_heads::Int=4,
                      hidden_multiplier::Int=4,
                      tag::AbstractString="n_embed",
                      kws...)

    log_files = String[]
    labels    = String[]

    for n_embed in nembeds
        if n_embed % n_heads != 0
            println("Skipping n_embed=$n_embed because it is not divisible by n_heads=$n_heads")
            continue
        end

        qk_dim = n_embed ÷ n_heads
        v_dim = n_embed ÷ n_heads
        n_hidden = hidden_multiplier * n_embed

        println("\n==============================")
        println("Training with n_embed = $n_embed")
        println("Derived dims: n_hidden=$n_hidden, qk_dim=$qk_dim, v_dim=$v_dim")
        println("==============================\n")

        args, model, test_loss, train_loss, log_file = train(
            MODEL;
            n_embed=n_embed,
            n_hidden=n_hidden,
            n_heads=n_heads,
            qk_dim=qk_dim,
            v_dim=v_dim,
            kws...
        )

        push!(log_files, log_file)
        push!(labels, "n_embed=$(n_embed), n_hidden=$(n_hidden)")
    end

    if !isempty(log_files)
        plot_sweep_comparison(log_files, labels; tag=tag, MODEL=MODEL)
    else
        println("No valid n_embed runs were executed.")
    end
end

# Convenience wrappers
sweep_learning_rates(lrs; MODEL=GPT, kws...) = 
    sweep_hparam(:lr, lrs; MODEL=MODEL, tag="learning_rate", kws...)

sweep_batch_sizes(batches; MODEL=GPT, kws...) =
    sweep_hparam(:batchsz, batches; MODEL=MODEL, tag="batch", kws...)
    
sweep_nlayers(nlayers; MODEL=GPT, kws...) =
    sweep_hparam(:n_layers, nlayers; MODEL=MODEL, tag="n_layers", kws...)

    sweep_nembed_wrapper(nembeds; MODEL=GPT, kws...) =
    sweep_nembed(nembeds; MODEL=MODEL, tag="n_embed", kws...)

    """
    inspect_forward(m::GPT, tokens)

Run a forward pass and return:
- tokens (input indices)
- token embeddings
- position embeddings
- combined embeddings (after dropout)
- final logits
"""
function inspect_forward(m::GPT, tokens)
    T, B = size(tokens)

    # Embeddings
    te = m.tok_embed(tokens)    # (n_embed, T, B)
    pe = m.pos_embed(1:T)       # (n_embed, T)
    x  = m.dropout(te .+ pe)    # (n_embed, T, B)

    # Pass through transformer blocks
    for blk in m.blocks
        x = blk(x)
    end

    x_ln   = m.layernorm1(x)
    logits = m.output_layer(x_ln)   # (vocab, T, B)

    return (
        tokens  = cpu(tokens),
        tok_emb = cpu(te),
        pos_emb = cpu(pe),
        hidden  = cpu(x_ln),
        logits  = cpu(logits),
    )
end

# Load a model from a checkpoint (see `jldsave` above).
# Handles checkpoints saved with older Args structs (missing fields are filled
# from current defaults — happens when new fields are added after a ckpt was saved).
function load_model(filename; MODEL=GPT)
    # Use jldopen to read only the keys we need.  JLD2.load() deserialises
    # every key eagerly — including opt_state, which contains CuArrays when
    # the checkpoint was saved on a CUDA machine — and explodes on CPU-only
    # hosts.  Selective access avoids touching opt_state entirely.
    raw_args, alphabet, model_state, best_epoch = jldopen(filename, "r") do f
        ra = f["args"]
        al = f["alphabet"]
        ms = f["model_state"]
        be = haskey(f, "best_epoch") ? f["best_epoch"] : nothing
        ra, al, ms, be
    end

    args = if raw_args isa Args
        raw_args
    else
        # propertynames/getproperty are overloaded by JLD2.ReconstructedMutable to
        # expose the saved field names; fieldnames(typeof(raw_args)) only sees the
        # wrapper's internal (:data,) field and misses every architecture hyperparameter.
        defaults    = Args()
        saved_names = propertynames(raw_args)
        Args(; (f => (f in saved_names ? getproperty(raw_args, f) : getfield(defaults, f))
                for f in fieldnames(Args))...)
    end

    if best_epoch !== nothing
        args.epochs = best_epoch
    end

    model = MODEL(args, alphabet)
    Flux.loadmodel!(model, model_state)
    return model, alphabet, args
end

end # module Innisvouls

# If executed directly from command line
if abspath(PROGRAM_FILE) == @__FILE__
    Innisvouls.main(ARGS)
end