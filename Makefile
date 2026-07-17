.PHONY: run test validate

run:
	python3 main.py

test:
	pytest -q

validate:
	python3 validate.py
