PYTHON ?= python3
.PHONY: test smoke
test:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) -m unittest discover -s tests -v
smoke:
	$(PYTHON) main.py --version
	$(PYTHON) main.py --help
