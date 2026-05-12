using ArgParse

# Global variables for REPL usage
global model = nothing

function main(cli_args)
    s = ArgParseSettings(description="Innisvouls: GPT and LSTM model for sequence generation")

    @add_arg_table! s begin
        "--training_file"
            help = "Path to input file for training"
            arg_type = String
            default = "ampsphere.dat"
        "--train"
            help = "Train a new model"
            action = :store_true
        "--use_early_stopping"
            help = "Use early stopping during training"
            action = :store_true
        "--epochs"
            help = "Number of epochs to train for"
            arg_type = Int
            default = 20
        "--load"
            help = "Filename of model to load from checkpoint"
            arg_type = String
            default = "model-checkpoint.jld2"
        "--prompt"
            help = "Generate text with given prompt seed"
            arg_type = String
            default = "_"
        "--length"
            help = "Length of generated text"
            arg_type = Int
            default = 80
        "--temperature"
            help = "Temperature for generation"
            arg_type = Float64
            default = 1.0
        "-N"
            help = "Number of FASTA sequences to generate"
            arg_type = Int
            default = 10
        "--model"
            help = "Model type: \"gpt\" or \"lstm\""
            arg_type = String
            default = "gpt"
        "--seed"
            help = "Random seed for reproducible training"
            arg_type = Int
            default = 1337
        "--gen-seed"
            help = "Random seed for generation (FASTA output)"
            arg_type = Int
            default = 1234
        "--out_file"
            help = "Output CSV file for generated sequences (default: results/generated/<model>/unfiltered.csv)"
            arg_type = String
            default = ""
        "--ckpt_name"
            help = "Filename for saving the model checkpoint during training"
            arg_type = String
            default = "model-checkpoint.jld2"
    end

    parsed_args = parse_args(cli_args, s)

    model_type = lowercase(parsed_args["model"])
    MODEL = model_type == "lstm" ? LSTMModel : GPT

    out_file = parsed_args["out_file"]
    if isempty(out_file)
        out_file = joinpath(get_generated_dir(MODEL), "unfiltered.csv")
    end

    ckpt_name = parsed_args["ckpt_name"]

    if parsed_args["train"]
        trained_args, trained_model, _, _, _ = train(MODEL;
            training_file = parsed_args["training_file"],
            epochs = parsed_args["epochs"],
            seed = parsed_args["seed"],
            use_early_stopping = parsed_args["use_early_stopping"],
            ckpt_name = ckpt_name,
        )
        global args = trained_args
        global model = trained_model
    else
        println("Loading model from checkpoint...")
        loaded_model, loaded_alphabet, loaded_args = load_model(parsed_args["load"]; MODEL=MODEL)
        global args = loaded_args
        global model = loaded_model |> device
    end

    if !isnothing(model)
        Random.seed!(parsed_args["gen-seed"])
        generate_FASTA(model, parsed_args["prompt"], parsed_args["length"];
            temperature = parsed_args["temperature"],
            N = parsed_args["N"],
            out_file = out_file)
    end
end

function generate_FASTA(model, seed, outlen; temperature=1.0, N=10, out_file="")
    sequences = String[]
    for i in 1:N
        seq   = generate(model, seed, outlen, temperature=temperature)
        words = split(seq, '_')
        # Guard against no '_' in output to avoid BoundsError
        peptide = length(words) >= 2 ? words[2] : words[1]
        push!(sequences, peptide)
        println(">seq$i")
        println(peptide)
        println()
    end
    if !isempty(out_file)
        mkpath(dirname(out_file))
        df = DataFrame(Sequence = sequences)
        CSV.write(out_file, df)
        println("Saved $(length(sequences)) sequences to $out_file")
    end
end

# For REPL usage:
# Set args = Args(n_embed=64, n_hidden=256, ...) to customize parameters
# Then call train() or load_model("model-checkpoint.jld2") to initialize the model
# Use generate(model, seed, length, temperature=t) to generate text