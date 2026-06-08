## finetune_gpt.jl
##
## Two-stage training for AMP GPT:
##   Stage 1: pretrain on AMPSphere (large)
##   Stage 2: finetune on DBAASP (small)
##
## Saves per-epoch metrics (CSV):
##   - ampsphere_training_metrics.csv
##   - finetune_training_metrics.csv
##
## Each row: epoch, train_loss, test_loss, train_perplexity, test_perplexity
##
## Run:
##   julia --project=. src/finetune_gpt.jl --both --ampsphere ampsphere.dat --dbaasp dbaasp.txt
##   julia --project=. src/finetune_gpt.jl --stage1 --ampsphere ampsphere.dat
##   julia --project=. src/finetune_gpt.jl --stage2 --dbaasp dbaasp.txt --pretrain_ckpt ampsphere_pretrain.jld2

include(joinpath(@__DIR__, "gpt_new.jl"))

using .Innisvouls
using ArgParse
using JLD2
using Random
using Flux
using MLUtils
using ProgressMeter
using CUDA
using cuDNN
using CSV
using DataFrames

const SHOW_PROGRESS = stdout isa Base.TTY
const VALID_AAS = Set("ACDEFGHIKLMNPQRSTVWY")
const FINETUNED_OUT_DIR     = normpath(joinpath(@__DIR__, "..", "..", "results", "generated", "finetuned"))
const DEFAULT_FINETUNED_OUT = joinpath(FINETUNED_OUT_DIR, "unfiltered.csv")

# ----------------------------
# GPU diagnostics
# ----------------------------
function gpu_banner()
    if CUDA.functional()
        CUDA.allowscalar(false)
        try
            println("Device: ", CUDA.device())
            println("GPU: ", CUDA.name(CUDA.device()))
        catch
            println("GPU detected (name unavailable)")
        end
    end
end

# ----------------------------
# Device selection (default GPU if available)
# ----------------------------
function pick_device(use_gpu::Bool)
    if use_gpu && CUDA.functional()
        return Flux.gpu
    else
        return Flux.cpu
    end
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
# Load AMPSphere (plain text or FASTA), join with "_"
# ----------------------------
function load_ampsphere(path::String; max_len::Union{Int,Nothing}=100)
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

    println("Loaded $(length(sequences)) AMPSphere sequences" *
            (max_len === nothing ? "" : " (filtered to length ≤ $max_len)"))
    println("Skipped: $n_bad invalid sequences, $n_empty empty lines")
    return join(sequences, "_") * "_"
end

# ----------------------------
# Load DBAASP (plain text or FASTA), join with "_"
# ----------------------------
function load_dbaasp(path::String; max_len::Int=30)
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
                    if !isempty(current_seq) && current_valid && length(current_seq) <= max_len
                        push!(sequences, current_seq)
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
            if !isempty(current_seq) && current_valid && length(current_seq) <= max_len
                push!(sequences, current_seq)
            end
        else
            for line in eachline(io)
                seq = strip(replace(uppercase(line), "\r" => ""))
                isempty(seq) && (n_empty += 1; continue)
                startswith(seq, ">") && continue

                if !all(c -> c in VALID_AAS, seq)
                    n_bad += 1
                    continue
                end
                length(seq) <= max_len || continue
                push!(sequences, seq)
            end
        end
    end

    println("Loaded $(length(sequences)) DBAASP sequences (max_len=$max_len)")
    println("Skipped: $n_bad invalid sequences, $n_empty empty lines")
    return join(sequences, "_") * "_"
end

# ----------------------------
# Build token tensors from text (CPU)
# ----------------------------
function getdata_from_text(text::String, args::Innisvouls.Args;
                           alphabet::Union{Vector{Char},Nothing}=nothing)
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

    Xs = reshape(chars[1:B*args.seqlen], args.seqlen, B)
    Ys = reshape(chars[2:B*args.seqlen+1], args.seqlen, B)
    Xs[1, :] .= stop

    Xs = map(c -> Int32(findfirst(==(c), alphabet)), Xs)
    Ys = Flux.onehotbatch(Ys, alphabet)

    numbatch = size(Xs, 2)
    split = floor(Int, (1-args.testpercent) * numbatch)

    trainX, trainY = Xs[:,1:split],       Ys[:,:,1:split]
    testX,  testY =  Xs[:,(split+1):end], Ys[:,:,(split+1):end]

    return alphabet, trainX, trainY, testX, testY
end

# ----------------------------
# Safe helper: try move full dataset to GPU (gpt.jl style), else fallback
# ----------------------------
function maybe_move_dataset!(device, trainX, trainY, testX, testY; data_on_gpu::Bool)
    if device === Flux.gpu && data_on_gpu
        try
            trainX, trainY, testX, testY = device.((trainX, trainY, testX, testY))
            println("✔ Moved full train/test tensors to GPU (gpt.jl-style).")
            return trainX, trainY, testX, testY, true
        catch e
            println("⚠ Could not move full dataset to GPU (likely OOM). Falling back to per-batch transfer.")
            println(" Error: $(typeof(e))")
            return trainX, trainY, testX, testY, false
        end
    else
        return trainX, trainY, testX, testY, false
    end
end

# ----------------------------
# Batched evaluation loss for fallback mode (CPU tensors + transfer)
# ----------------------------
# function batched_loss(model, X_cpu, Y_cpu, device; batchsz::Int=128, max_batches::Int=1000)
#     Flux.testmode!(model)
#     n = size(X_cpu, 2)
#     tot = 0.0
#     nb = 0
#     for i in 1:batchsz:n
#         j = min(i + batchsz - 1, n)
#         x = device(X_cpu[:, i:j])
#         y = device(Y_cpu[:, :, i:j])
#         tot += Flux.logitcrossentropy(model(x), y)
#         nb += 1
#         nb >= max_batches && break
#     end
#     return tot / max(nb, 1)
# end

# ----------------------------
# Batched evaluation loss
# Works whether dataset lives on CPU or GPU
# ----------------------------
function dataset_loss(model, X, Y, device;
                      batchsz::Int=128,
                      max_batches::Union{Int,Nothing}=nothing,
                      data_already_on_device::Bool=false)

    Flux.testmode!(model)

    loader = MLUtils.DataLoader((X, Y), batchsize=batchsz, shuffle=false)

    total_loss = 0.0
    total_items = 0
    nb = 0

    for (x, y) in loader
        xx = data_already_on_device ? x : device(x)
        yy = data_already_on_device ? y : device(y)

        l = Flux.logitcrossentropy(model(xx), yy)
        bsz = size(xx, 2)

        total_loss += Float64(l) * bsz
        total_items += bsz
        nb += 1

        if max_batches !== nothing && nb >= max_batches
            break
        end
    end

    return total_loss / max(total_items, 1)
end
# ----------------------------
# Metrics logging (simple CSV per stage)
# ----------------------------
function init_metrics_file(path::String)
    open(path, "w") do io
        println(io, "epoch,train_loss,test_loss,train_perplexity,test_perplexity")
    end
end

function append_metrics!(path::String, epoch::Int, train_loss::Float64, test_loss::Float64)
    train_ppl = exp(train_loss)
    test_ppl  = exp(test_loss)
    open(path, "a") do io
        println(io, "$epoch,$train_loss,$test_loss,$train_ppl,$test_ppl")
    end
end

# ============================================================
# Stage 1
# ============================================================
function pretrain_ampsphere(ampsphere_path::String;
                           max_len::Union{Int,Nothing}=100,
                           ckpt_out::String="ampsphere_pretrain.jld2",
                           metrics_file::String="ampsphere_training_metrics.csv",
                           seed::Int=1337,
                           use_gpu::Bool=true,
                           data_on_gpu::Bool=false,
                           train_batchsz::Int=512,
                           eval_batchsz::Int=256,
                           max_eval_batches::Union{Int,Nothing}=nothing,
                           kws...)
    Random.seed!(seed)

    println("\n" * "="^60)
    println("STAGE 1: Pre-training on AMPSphere")
    println("="^60)

    args = Innisvouls.Args(; seqlen=128, epochs=400, lr=1e-3, batchsz=train_batchsz, kws...)
    text = load_ampsphere(ampsphere_path; max_len=max_len)
    alphabet, trainX, trainY, testX, testY = getdata_from_text(text, args)

    println("Train blocks: $(size(trainX,2)), Test blocks: $(size(testX,2))")

    device = pick_device(use_gpu)
    println("Selected device: ", device === Flux.gpu ? "GPU" : "CPU")

    model = Innisvouls.GPT(args, alphabet) |> device
    opt_state = Flux.setup(Adam(args.lr), model)

    println("  ── Transformer dims ────────────────────────────────────")
    println("  n_embed         : $(args.n_embed)   (token/position embedding dim)")
    println("  n_hidden        : $(args.n_hidden)  (MLP hidden dim, should = 4×n_embed = $(4*args.n_embed))")
    println("  n_heads         : $(args.n_heads)   (attention heads)")
    println("  qk_dim          : $(args.qk_dim)    (query/key dim per head, should = n_embed÷n_heads = $(args.n_embed÷args.n_heads))")
    println("  v_dim           : $(args.v_dim)     (value dim per head, should = n_embed÷n_heads = $(args.n_embed÷args.n_heads))")
    println("  n_layers        : $(args.n_layers)  (transformer blocks)")
    println("  seqlen          : $(args.seqlen)    (context length / positional embedding size)")
    println("  dropout         : $(args.dropout)   (dropout probability)")
    println("  lr              : $(args.lr)        (learning rate)")
    println("  batchsz         : $(args.batchsz)   (training batch size)")

    trainX, trainY, testX, testY, on_gpu_data =
        maybe_move_dataset!(device, trainX, trainY, testX, testY; data_on_gpu=data_on_gpu)

    loader = MLUtils.DataLoader((trainX, trainY), batchsize=args.batchsz, shuffle=true)

    loss(m, xs, ys) = Flux.logitcrossentropy(m(xs), ys)

    best_test_loss = Inf
    best_epoch     = 0
    val_loss_ref = Ref{Float64}(Inf)
    es = Flux.early_stopping(() -> val_loss_ref[], 15; init_score=Inf)

    # --- simple metrics file for Stage 1 ---
    init_metrics_file(metrics_file)

    # --- one progress bar per epoch ---
    epbar = Progress(args.epochs; desc="AMPSphere epochs", enabled=SHOW_PROGRESS)

    for epoch in 1:args.epochs
        Flux.trainmode!(model)

        # No per-batch progress (requested: 1 progress bar per epoch)
        for (x, y) in loader
            xx = (on_gpu_data || device === Flux.cpu) ? x : device(x)
            yy = (on_gpu_data || device === Flux.cpu) ? y : device(y)

            grad = Flux.gradient(model) do m
                loss(m, xx, yy)
            end
            Flux.update!(opt_state, model, grad[1])
        end

        Flux.testmode!(model)

        test_loss = dataset_loss(
            model, testX, testY, device;
            batchsz=eval_batchsz,
            max_batches=max_eval_batches,
            data_already_on_device=on_gpu_data
        )

        train_loss = dataset_loss(
            model, trainX, trainY, device;
            batchsz=eval_batchsz,
            max_batches=max_eval_batches,
            data_already_on_device=on_gpu_data
        )

        val_loss_ref[] = Float64(test_loss)

        println("epoch $epoch | test=$(round(test_loss,digits=4)) | train=$(round(train_loss,digits=4))")

        # Save 4 metrics for this epoch
        append_metrics!(metrics_file, epoch, Float64(train_loss), Float64(test_loss))

        if es()
            println("Early stopping at epoch $epoch")
            next!(epbar)
            break
        end

        if test_loss < best_test_loss
            best_test_loss = test_loss
            best_epoch     = epoch
            jldsave(ckpt_out,
                model_state = Flux.state(model |> cpu),
                opt_state   = opt_state,
                alphabet    = alphabet,
                args        = args,
                best_epoch  = best_epoch,
            )
            println(" → Saved checkpoint to $ckpt_out")
        end

        (device === Flux.gpu) && CUDA.reclaim()
        next!(epbar)
    end

    println("Saved AMPSphere metrics to: $metrics_file")
    return model, alphabet, args
end

# ============================================================
# Stage 2
# ============================================================
function finetune_dbaasp(dbaasp_path::String, pretrain_ckpt::String;
                        max_len::Int=30,
                        ckpt_out::String="finetuned_model.jld2",
                        metrics_file::String="finetune_training_metrics.csv",
                        seed::Int=1337,
                        use_gpu::Bool=true,
                        data_on_gpu::Bool=true, # DBAASP is small: default true
                        train_batchsz::Int=256,
                        eval_batchsz::Int=256,
                        max_eval_batches::Union{Int,Nothing}=nothing,
                        kws...)
    Random.seed!(seed)

    println("\n" * "="^60)
    println("STAGE 2: Fine-tuning on DBAASP")
    println("="^60)

    saved_args     = JLD2.load(pretrain_ckpt, "args")
    saved_alphabet = JLD2.load(pretrain_ckpt, "alphabet")
    saved_state    = JLD2.load(pretrain_ckpt, "model_state")

    ft_args = Innisvouls.Args(;
        training_file = dbaasp_path,
        n_embed  = saved_args.n_embed,
        n_hidden = saved_args.n_hidden,
        n_heads  = saved_args.n_heads,
        qk_dim   = saved_args.qk_dim,
        v_dim    = saved_args.v_dim,
        n_layers = saved_args.n_layers,
        seqlen   = saved_args.seqlen,
        batchsz  = train_batchsz,
        dropout  = 0.1,
        lr       = 1e-4,
        epochs   = 3,
        testpercent = 0.1,
        kws...
    )

    text = load_dbaasp(dbaasp_path; max_len=max_len)

    dbaasp_chars = unique(collect(text))
    new_chars = filter(c -> !(c in saved_alphabet), dbaasp_chars)
    merged_alphabet = unique([saved_alphabet..., new_chars...])

    alphabet, trainX, trainY, testX, testY = getdata_from_text(text, ft_args; alphabet=merged_alphabet)

    println("Loaded text length: ", length(text))
    println("seqlen: ", ft_args.seqlen)
    println("batchsz: ", ft_args.batchsz)
    println("Train blocks: ", size(trainX, 2))
    println("Test blocks: ", size(testX, 2))
    println("Total blocks: ", size(trainX, 2) + size(testX, 2))

    device = pick_device(use_gpu)
    println("Selected device: ", device === Flux.gpu ? "GPU" : "CPU")

    model = Innisvouls.GPT(ft_args, alphabet) |> device
    Flux.loadmodel!(model, saved_state)

    opt_state = Flux.setup(Adam(ft_args.lr), model)

    trainX, trainY, testX, testY, on_gpu_data =
        maybe_move_dataset!(device, trainX, trainY, testX, testY; data_on_gpu=data_on_gpu)

    loader = MLUtils.DataLoader((trainX, trainY), batchsize=ft_args.batchsz, shuffle=true)

    loss(m, xs, ys) = Flux.logitcrossentropy(m(xs), ys)

    best_test_loss = Inf
    best_epoch     = 0
    val_loss_ref = Ref{Float64}(Inf)
    es = Flux.early_stopping(() -> val_loss_ref[], 15; init_score=Inf)

    # --- simple metrics file for Stage 2 ---
    init_metrics_file(metrics_file)

    # --- one progress bar per epoch ---
    epbar = Progress(ft_args.epochs; desc="Finetune epochs", enabled=SHOW_PROGRESS)

    for epoch in 1:ft_args.epochs
        Flux.trainmode!(model)

        for (x, y) in loader
            xx = (on_gpu_data || device === Flux.cpu) ? x : device(x)
            yy = (on_gpu_data || device === Flux.cpu) ? y : device(y)

            grad = Flux.gradient(model) do m
                loss(m, xx, yy)
            end
            Flux.update!(opt_state, model, grad[1])
        end

        Flux.testmode!(model)

        test_loss = dataset_loss(
            model, testX, testY, device;
            batchsz=eval_batchsz,
            max_batches=max_eval_batches,
            data_already_on_device=on_gpu_data
        )

        train_loss = dataset_loss(
            model, trainX, trainY, device;
            batchsz=eval_batchsz,
            max_batches=max_eval_batches,
            data_already_on_device=on_gpu_data
        )

        val_loss_ref[] = Float64(test_loss)

        println("epoch $epoch | test=$(round(test_loss,digits=4)) | train=$(round(train_loss,digits=4))")

        # Save 4 metrics for this epoch
        append_metrics!(metrics_file, epoch, Float64(train_loss), Float64(test_loss))

        if es()
            println("Early stopping at epoch $epoch")
            next!(epbar)
            break
        end

        if test_loss < best_test_loss
            best_test_loss = test_loss
            best_epoch     = epoch
            jldsave(ckpt_out,
                model_state = Flux.state(model |> cpu),
                opt_state   = opt_state,
                alphabet    = alphabet,
                args        = ft_args,
                best_epoch  = best_epoch,
            )
            println(" → Saved checkpoint to $ckpt_out")
        end

        (device === Flux.gpu) && CUDA.reclaim()
        next!(epbar)
    end

    println("Saved finetune metrics to: $metrics_file")
    return model, alphabet, ft_args
end

# ============================================================
# CLI
# ============================================================
function parse_finetune_args()
    s = ArgParseSettings(description="Two-stage GPT fine-tuning: AMPSphere → DBAASP")
    @add_arg_table! s begin
        "--stage1"
        help = "Run Stage 1: pre-train on AMPSphere"
        action = :store_true

        "--stage2"
        help = "Run Stage 2: fine-tune on DBAASP"
        action = :store_true

        "--both"
        help = "Run both stages sequentially"
        action = :store_true

        "--generate"
        help = "Generate peptides from a checkpoint"
        action = :store_true

        "--out_file"
        help = "Output CSV file for generated peptides"
        arg_type = String
        default = DEFAULT_FINETUNED_OUT

        "--N"
        help = "Number of peptides to generate"
        arg_type = Int
        default = 40000

        "--gen_max_len"
        help = "Maximum generated peptide length"
        arg_type = Int
        default = 30

        "--temperature"
        help = "Sampling temperature for generation"
        arg_type = Float64
        default = 1.0

        "--ampsphere"
        help = "Path to AMPSphere plain-text or FASTA"
        arg_type = String
        default = "ampsphere.dat"

        "--dbaasp"
        help = "Path to DBAASP plain-text or FASTA"
        arg_type = String
        default = "dbaasp.txt"

        "--pretrain_ckpt"
        help = "Stage 1 checkpoint path"
        arg_type = String
        default = "ampsphere_pretrain.jld2"

        "--finetune_ckpt"
        help = "Stage 2 checkpoint path"
        arg_type = String
        default = "finetuned_model.jld2"

        "--pretrain_csv"
        help = "CSV file for pre-training metrics"
        arg_type = String
        default = "ampsphere_training_metrics.csv"

        "--finetune_csv"
        help = "CSV file for fine-tuning metrics"
        arg_type = String
        default = "finetune_training_metrics.csv"

        "--load"
        help = "Checkpoint to load for generation"
        arg_type = String
        default = "finetuned_model.jld2"

        "--no_gpu"
        help = "Force CPU"
        action = :store_true

        "--data_on_gpu"
        help = "Try gpt.jl-style: move full train/test tensors to GPU once (auto fallback if OOM)"
        action = :store_true

        "--stage1_batchsz"
        help = "Training batch size for Stage 1"
        arg_type = Int
        default = 256

        "--stage2_batchsz"
        help = "Training batch size for Stage 2"
        arg_type = Int
        default = 256

        "--eval_batchsz"
        help = "Eval batch size (used only in fallback mode)"
        arg_type = Int
        default = 256

        "--max_eval_batches"
        help = "Max eval batches (used only in fallback mode)"
        arg_type = Int
        default = 0

        "--max_len_ampsphere"
        help = "Max sequence length from AMPSphere (0 = no filter)"
        arg_type = Int
        default = 100

        "--seed"
        help = "Random seed"
        arg_type = Int
        default = 42
    end
    return parse_args(s)
end

# ============================================================
# Generation from checkpoint
# ============================================================
function generate_from_checkpoint(ckpt_path::String;
    out_file::String = DEFAULT_FINETUNED_OUT,
    N::Int = 40000,
    max_len::Int = 30,
    temperature::Float64 = 1.0,
    seed::Int = 1234
)
    Random.seed!(seed)
    println("Loading checkpoint: $ckpt_path")
    model, alphabet, args = Innisvouls.load_model(ckpt_path)
    println("  n_embed=$(args.n_embed)  n_hidden=$(args.n_hidden)  n_heads=$(args.n_heads)  n_layers=$(args.n_layers)")
    println("  seqlen=$(args.seqlen)  dropout=$(args.dropout)  lr=$(args.lr)  epochs=$(args.epochs)")
    println("  training_file=$(args.training_file)")

    sequences = String[]

    pbar = Progress(N; desc="Generating peptides", enabled=SHOW_PROGRESS)

    for i in 1:N
        raw_seq = Innisvouls.generate(model, "_", max_len; temperature=temperature)
        parts = split(raw_seq, '_')
        nonempty_parts = filter(!isempty, parts)
        seq = isempty(nonempty_parts) ? "" : nonempty_parts[1]

        if length(seq) > max_len
            seq = seq[1:max_len]
        end

        push!(sequences, seq)
        next!(pbar)
    end

    mkpath(dirname(out_file))
    df = DataFrame(Sequence = sequences)
    CSV.write(out_file, df)

    println("Saved $(nrow(df)) attempts to $out_file")
end

function main_finetune()
    pargs = parse_finetune_args()
    gpu_banner()

    use_gpu = !pargs["no_gpu"]
    data_on_gpu = pargs["data_on_gpu"]
    max_len_amp = pargs["max_len_ampsphere"] == 0 ? nothing : pargs["max_len_ampsphere"]
    max_eval_batches = pargs["max_eval_batches"] == 0 ? nothing : pargs["max_eval_batches"]
    
    if pargs["both"] || pargs["stage1"]
        pretrain_ampsphere(
            pargs["ampsphere"];
            max_len = max_len_amp,
            ckpt_out = pargs["pretrain_ckpt"],
            metrics_file = pargs["pretrain_csv"],
            seed = pargs["seed"],
            use_gpu = use_gpu,
            data_on_gpu = data_on_gpu,
            train_batchsz = pargs["stage1_batchsz"],
            eval_batchsz = pargs["eval_batchsz"],
            max_eval_batches = max_eval_batches,
        )
    end

    if pargs["both"] || pargs["stage2"]
        finetune_dbaasp(
            pargs["dbaasp"],
            pargs["pretrain_ckpt"];
            ckpt_out = pargs["finetune_ckpt"],
            metrics_file = pargs["finetune_csv"],
            seed = pargs["seed"],
            use_gpu = use_gpu,
            data_on_gpu = data_on_gpu, # recommended for DBAASP
            train_batchsz = pargs["stage2_batchsz"],
            eval_batchsz = pargs["eval_batchsz"],
            max_eval_batches = max_eval_batches,
        )
    end

    if pargs["generate"]
        generate_from_checkpoint(
            pargs["load"];
            out_file = pargs["out_file"],
            N = pargs["N"],
            max_len = pargs["gen_max_len"],
            temperature = pargs["temperature"],
            seed = pargs["seed"],
        )
        return
    end
end



if abspath(PROGRAM_FILE) == @__FILE__
    main_finetune()
end 