# CONFIG = {
#     # Paths
#     'pt_file':     '/mnt/data/shyam/sarthak/SPARK_DAFT/processed_embeddings_128.pt',
#     'labels_csv':  '/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv',
#     'output_dir':  '/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs',
#
#     # Model
#     'embed_dim':       1280,
#     'num_layers':      2,
#     'num_heads':       16,       # 1280 / 16 = 80 per head
#     'dim_feedforward': 2560,     # 2x embed_dim
#     'dropout':         0.5,
#     'max_len':         1200,
#
#     # Training
#     'epochs':          80,
#     'batch_size':      16,       # multi GPU run
#     'lr':              2e-5,	 # slightly lower
#     'weight_decay':    1e-3,	 # up from 5e-4
#     'grad_clip':       1.0,
#     'warmup_epochs':   8,
#
#     # CV
#     'n_folds':         5,
#     'seed':            42,
# }

#April 08 runs
# CONFIG = {
#     # Paths (unchanged)
#     'pt_file':     '/mnt/data/shyam/sarthak/SPARK_DAFT/processed_embeddings_512.pt',
#     'labels_csv':  '/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv',
#     'output_dir':  '/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs_512_apr_08',
#
#     # Model (unchanged)
#     'embed_dim':       1280,
#     'num_layers':      2,
#     'num_heads':       16,
#     'dim_feedforward': 2560,
#     'dropout':         0.5,
#     'max_len':         1200,
#
#     # Training
#     'epochs':          80,
#     'batch_size':      32,       # 32
#     'lr':              3e-5,     # ← halved from 2e-5 (linear scaling with eff. batch)
#     'weight_decay':    1e-3,
#     'grad_clip':       1.0,
#     'warmup_epochs':   8,        # ← keep; covers more steps now, which helps
#
#     # CV (unchanged)
#     'n_folds':         5,
#     'seed':            42,
# }

# #April 09 runs
# CONFIG = {
#     # Paths 
#     'pt_file':     '/mnt/data/shyam/sarthak/SPARK_DAFT/processed_embeddings_256.pt',
#     'labels_csv':  '/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv',
#     'output_dir':  '/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs_256_apr_20',

#     # Model
#     'embed_dim':       1280, #dimension of each token
#     'num_layers':      2,
#     'num_heads':       16,
#     'dim_feedforward': 2560,
#     'dropout':         0.5,
#     'max_len':         1200, #total tokens

#     # Training
#     'epochs':          120,
#     'batch_size':      32,       # 32
#     'lr':              3e-5,     # ← halved from 2e-5 (linear scaling with eff. batch)
#     'weight_decay':    1e-3,
#     'grad_clip':       1.0,
#     'warmup_epochs':   8,        # ← keep; covers more steps now, which helps

#     # CV (unchanged)
#     'n_folds':         5,
#     'seed':            42,
# }



#Apr 20 run, without the positional embeddings
CONFIG = {
    # Paths 
    'pt_file':     '/mnt/data/shyam/sarthak/SPARK_DAFT/processed_embeddings_512.pt',
    'labels_csv':  '/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv',
    'output_dir':  '/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs_512_apr_21',

    # Model
    'embed_dim':       1280, #dimension of each token
    'num_layers':      2,
    'num_heads':       8,
    'dim_feedforward': 2560,
    'dropout':         0.1,
    'max_len':         1200, #total tokens

    # Training
    'epochs':          60,
    'batch_size':      32,       # 32
    'lr':              1e-4,     # ← halved from 2e-5 (linear scaling with eff. batch)
    'weight_decay':    1e-4,
    'grad_clip':       1.0,
    'warmup_epochs':   8,        # ← keep; covers more steps now, which helps

    # CV (unchanged)
    'n_folds':         5,
    'seed':            42,
}

