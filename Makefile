.PHONY: run test clean

run:
	python src/pipeline.py

test:
	python -m pytest tests -q

clean:
	python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('*') if p.is_dir() and p.name in {'__pycache__', '.pytest_cache', '.ipynb_checkpoints'}]"
