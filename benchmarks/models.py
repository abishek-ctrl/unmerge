"""The benchmark models: the first ones in the random order of the survey, by base."""

LOW = {
    "Qwen/Qwen2.5-0.5B-Instruct": [
        "Mattimax/DAC5.8-0.5B",
        "McK41/vesta-2.2",
        "Nanthasit/sakthai-context-0.5b-merged-v8",
    ],
    "Qwen/Qwen3-0.6B": [
        "MubitLabs/Mubit-Browser-Qwen3-0.6B-RouterGuard",
        "sengtha/Qwen3-0.6B-khm-ft3",
        "ipartzix/qwen3-0.6b-banking77-v1",
    ],
    "unsloth/Llama-3.2-1B-Instruct": [
        "Zack-Z/llama32_1bi_CoTsft_rs0_1_5cut_gem3all_e2",
        "mlkro/Llama-3.2-1B-Instruct-EN-SynthDolly-2C",
    ],
    # 14.5 GB each: use stream.py, which never holds the whole files
    "mistralai/Mistral-7B-Instruct-v0.3": ["kodetr/stunting-7B-Mistral-v2"],
}
OTHER = {
    "Qwen/Qwen3-0.6B": [
        "kaushik-harsh-99/Math-Instruct-v1",
        "faridbagheri/qwen3-0.6b-masakhapos-yoruba-full-ft",
    ]
}
