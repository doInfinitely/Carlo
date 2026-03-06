.PHONY: test test-core test-chess test-models test-mutation test-mcts test-evaluator test-orchestrator lint

test:
	python -m pytest tests/ -v

test-core:
	python -m pytest tests/test_core_models.py -v

test-chess:
	python -m pytest tests/test_encoding.py tests/test_engine.py tests/test_elo.py -v

test-models:
	python -m pytest tests/test_preference_model.py -v

test-mutation:
	python -m pytest tests/test_mutation_weight.py tests/test_mutation_arch.py -v

test-mcts:
	python -m pytest tests/test_mcts_tree.py tests/test_mcts_ucb.py tests/test_mcts_parallel.py -v

test-evaluator:
	python -m pytest tests/test_evaluator.py -v

test-orchestrator:
	python -m pytest tests/test_orchestrator.py -v

lint:
	python -m py_compile src/core/config.py
	python -m py_compile src/core/models.py
	python -m py_compile src/core/interfaces.py
	python -m py_compile src/chess/encoding.py
	python -m py_compile src/chess/engine.py
	python -m py_compile src/chess/elo.py

run:
	python -m scripts.mcts_run --iterations 20 --branch-factor 2 --games-per-eval 2

baseline:
	python -m scripts.baseline --num-models 4 --games-per-pair 2
