#!/usr/bin/env python3
"""End-to-end test: create tiny model, convert, load in C++, run forward pass."""

import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import subprocess
import numpy as np

try:
    from safetensors.numpy import save_file
except ImportError:
    print("SKIP: safetensors not installed")
    sys.exit(0)

HIDDEN = 256
N_HEADS = 4
N_LAYERS = 2
VOCAB = 256
FF = 512
MASK_ID = 200

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--device")
    parser.add_argument("--keep-gguf")
    parser.add_argument(
        "--quantize", choices=("q4_k_m", "q6_k"),
        help="quantize the generated F32 model before testing",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    build_dir = args.build_dir
    if not os.path.isabs(build_dir):
        build_dir = os.path.join(project_dir, build_dir)

    test_binary = os.path.join(build_dir, "test-forward")
    if not os.path.exists(test_binary):
        print(f"SKIP: test-forward binary not found at {test_binary}")
        sys.exit(0)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_dir = os.path.join(tmpdir, "model")
        os.makedirs(model_dir)

        config = {
            "hidden_size": HIDDEN,
            "num_attention_heads": N_HEADS,
            "num_key_value_heads": N_HEADS,
            "num_hidden_layers": N_LAYERS,
            "intermediate_size": FF,
            "vocab_size": VOCAB,
            "max_position_embeddings": 512,
            "rope_theta": 500000.0,
            "rms_norm_eps": 1e-5,
            "mask_token_id": MASK_ID,
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config, f)

        rng = np.random.default_rng(42)
        tensors = {}
        tensors["model.transformer.wte.weight"] = rng.standard_normal((VOCAB, HIDDEN)).astype(np.float32)
        tensors["model.transformer.ln_f.weight"] = np.ones(HIDDEN, dtype=np.float32)
        tensors["model.transformer.ff_out.weight"] = rng.standard_normal((VOCAB, HIDDEN)).astype(np.float32)

        for i in range(N_LAYERS):
            p = f"model.transformer.blocks.{i}"
            tensors[f"{p}.attn_norm.weight"] = np.ones(HIDDEN, dtype=np.float32)
            tensors[f"{p}.q_proj.weight"]    = rng.standard_normal((HIDDEN, HIDDEN)).astype(np.float32)
            tensors[f"{p}.k_proj.weight"]    = rng.standard_normal((HIDDEN, HIDDEN)).astype(np.float32)
            tensors[f"{p}.v_proj.weight"]    = rng.standard_normal((HIDDEN, HIDDEN)).astype(np.float32)
            tensors[f"{p}.attn_out.weight"]  = rng.standard_normal((HIDDEN, HIDDEN)).astype(np.float32)
            tensors[f"{p}.ff_norm.weight"]   = np.ones(HIDDEN, dtype=np.float32)
            tensors[f"{p}.ff_proj.weight"]   = rng.standard_normal((FF, HIDDEN)).astype(np.float32)
            tensors[f"{p}.up_proj.weight"]   = rng.standard_normal((FF, HIDDEN)).astype(np.float32)
            tensors[f"{p}.ff_out.weight"]    = rng.standard_normal((HIDDEN, FF)).astype(np.float32)

        save_file(tensors, os.path.join(model_dir, "model.safetensors"))

        # Convert to GGUF
        f32_gguf_path = os.path.join(tmpdir, "tiny-f32.gguf")
        converter = os.path.join(project_dir, "tools", "convert-llada.py")

        result = subprocess.run([
            sys.executable, converter,
            "--input", model_dir,
            "--output", f32_gguf_path,
        ], capture_output=True, text=True)

        if result.returncode != 0:
            print("Converter failed:")
            print(result.stderr)
            sys.exit(1)

        print("Converter OK")

        gguf_path = f32_gguf_path
        if args.quantize:
            quantizer = os.path.join(build_dir, "diffuse-quantize")
            if not os.path.exists(quantizer):
                print(f"FAIL: diffuse-quantize not found at {quantizer}")
                sys.exit(1)
            gguf_path = os.path.join(tmpdir, f"tiny-{args.quantize}.gguf")
            result = subprocess.run(
                [quantizer, f32_gguf_path, gguf_path, args.quantize],
                capture_output=True, text=True, timeout=30,
            )
            print(result.stderr)
            if result.returncode != 0:
                print(f"FAIL: quantizer exited with code {result.returncode}")
                sys.exit(1)

        # Run C++ test-forward with the GGUF file
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{build_dir}:{build_dir}/ggml/src"

        command = [test_binary, gguf_path]
        if args.device:
            command.append(args.device)

        result = subprocess.run(
            command,
            capture_output=True, text=True, env=env, timeout=30,
        )

        print("C++ test-forward output:")
        print(result.stderr)
        if result.returncode != 0:
            print(f"FAIL: test-forward exited with code {result.returncode}")
            sys.exit(1)

        # Exercise the real dump-logits executable through the same Python
        # wrapper used for PyTorch/C++ validation.
        validator_path = os.path.join(project_dir, "tools", "validate-logits.py")
        validator_spec = importlib.util.spec_from_file_location(
            "diffuse_validate_logits", validator_path)
        validator = importlib.util.module_from_spec(validator_spec)
        validator_spec.loader.exec_module(validator)

        dump_binary = os.path.join(build_dir, "dump-logits")
        dump_tokens = [1, 2, 3, 4]
        dumped_logits = validator.run_cpp(
            gguf_path, dump_binary, dump_tokens,
            n_threads=4, device=args.device)
        if dumped_logits.shape != (len(dump_tokens), VOCAB):
            print(f"FAIL: unexpected dumped logit shape {dumped_logits.shape}")
            sys.exit(1)
        if not np.all(np.isfinite(dumped_logits)):
            print("FAIL: dump-logits returned non-finite values")
            sys.exit(1)
        print("dump-logits wrapper OK")

        if args.device:
            cache_binary = os.path.join(build_dir, "test-cache")
            result = subprocess.run(
                [cache_binary, gguf_path, args.device],
                capture_output=True, text=True, env=env, timeout=30,
            )
            print("C++ test-cache output:")
            print(result.stderr)
            if result.returncode != 0:
                print(f"FAIL: test-cache exited with code {result.returncode}")
                sys.exit(1)

            ar_binary = os.path.join(build_dir, "test-ar")
            ar_command = [ar_binary, gguf_path, args.device]
            if args.quantize:
                # Quantized matmuls use backend-specific kernels and reduction
                # orders. Keep the F32 gate strict while allowing the small
                # cross-backend variance observed in Q4_K_M AR graphs. The AR
                # test still requires exact greedy generated-token equality.
                ar_command.append("0.003")
            result = subprocess.run(
                ar_command,
                capture_output=True, text=True, env=env, timeout=30,
            )
            print("C++ test-ar output:")
            print(result.stderr)
            if result.returncode != 0:
                print(f"FAIL: test-ar exited with code {result.returncode}")
                sys.exit(1)

        if args.keep_gguf:
            output_path = os.path.abspath(args.keep_gguf)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            shutil.copy2(gguf_path, output_path)
            print(f"Kept synthetic GGUF at {output_path}")

        print("\nEnd-to-end test PASSED!")


if __name__ == "__main__":
    main()
