SHELL := /usr/bin/env bash
PYTHON ?= python3
PORT ?= 8080
MODEL_DIR ?= $(CURDIR)/models/inkling2-mlx-4bit
DRAFT_DIR ?= $(CURDIR)/models/inkling2-dflash2-q8

.PHONY: help install build-dequant convert serve test bench clean

help:
	@echo "CEM — Inkling-2-Mini MLX engine"
	@echo ""
	@echo "  make install        install the package in editable mode"
	@echo "  make build-dequant  build inkling_mlx/_ggml_dequant.dylib (needs LLAMA_CPP_DIR)"
	@echo "  make convert        convert GGUF weights to MLX safetensors"
	@echo "  make serve          start the OpenAI-compatible server (MODE=auto)"
	@echo "  make test           run kernel unit tests"
	@echo "  make bench          run the benchmark script against PORT=$(PORT)"
	@echo "  make clean          remove caches and build artifacts"

install:
	$(PYTHON) -m pip install -e '.[dev]'

build-dequant:
	./scripts/build_dequant.sh

convert: build-dequant
	$(PYTHON) -m inkling_mlx.convert

serve:
	./serve.sh $(or $(MODE),auto)

test:
	PYTHONPATH=$(CURDIR) $(PYTHON) -m pytest -q tests

bench:
	$(PYTHON) scripts/bench_metrics.py $(PORT)

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
