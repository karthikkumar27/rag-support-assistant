.PHONY: run test validate

run:
	python3 main.py

test:
	python3 -m pytest -q

validate:
	python3 validate.py
