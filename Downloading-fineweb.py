from huggingface_hub import snapshot_download

folder = snapshot_download("HuggingfaceFW/fineweb",
                           repo_type="dataset",
                           local_dir="./fine/",
                           allow_patterns="sample/10BT/*")