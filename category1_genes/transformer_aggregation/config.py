CONFIG = {
    # Paths
    'pt_file':     '/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_ready_1024.pt',
    'labels_csv':  '/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv',
    'output_dir':  '/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs',

    # Model
    'embed_dim':       1280,
    'num_layers':      6,
    'num_heads':       16,       # 1280 / 16 = 80 per head
    'dim_feedforward': 5120,     # 4x embed_dim
    'dropout':         0.1,
    'max_len':         1200,

    # Training
    'epochs':          40,
    'batch_size':      32,       # per GPU → 128 effective across 4 GPUs
    'lr':              1e-4,
    'weight_decay':    1e-5,
    'grad_clip':       1.0,
    'warmup_epochs':   3,

    # CV
    'n_folds':         5,
    'seed':            42,
}