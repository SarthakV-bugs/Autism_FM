# config.py Run 2 on Apr 10, apr 30 

CONFIG = {
    # ===================== DATA =====================
    "h5_file": "/mnt/data/shyam/sarthak/SPARK_DAFT/embeddings/embeddings_flank256/embeddings_flank256_subset5k_merged.h5",
    "processed_pt": "/mnt/data/shyam/sarthak/SPARK_DAFT/hier_transformer/processed_hier_256.pt",
    "labels_csv": "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv",
    "soft_risk_csv": "/mnt/data/shyam/sarthak/SPARK_DAFT/multi_model_classifier_plots/predictions_SVM_RBF.csv",
    # "pool_type" : "attn" , #cls or masked_mean

    # ===================== MODEL ====================
    "embed_dim": 1280,
    "max_len": 1200,
    "num_heads": 8,
    "dim_feedforward": 2048,
    "num_layers": 4,
    "dropout": 0.1,

    # ==================== TRAINING ==================
    "batch_size": 16,
    "epochs": 80, #60 for Run 2
    "warmup_epochs": 8, #4 for Run 2
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "seed": 42,
    "n_folds": 5,
    "output_dir": "/mnt/data/shyam/sarthak/SPARK_DAFT/hier_transformer/runs_256_attn_pool_5k_merged_apr_30",

    # ==================== MULTI-TASK ================
    "soft_risk_weight": 0.0,  # MSE weight #updated to 0.0 for ablation test (training without SVM loss) on Apr 9
}
