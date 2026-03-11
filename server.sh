#!/bin/bash
llama-server \
    -m Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf \
    --port 8001 \
    --n-gpu-layers -1 \
    --ctx-size 4096

# Modelos 0.5B são muito limiados. Melhor resultado com 7B code. 
